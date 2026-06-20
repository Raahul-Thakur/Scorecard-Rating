import numpy as np
import pandas as pd


def psi(expected: pd.Series, actual: pd.Series, buckets: int = 10) -> float:
    expected = expected.dropna()
    actual = actual.dropna()

    if expected.empty or actual.empty:
        return 0.0

    if pd.api.types.is_numeric_dtype(expected) and pd.api.types.is_numeric_dtype(actual):
        return numeric_psi(expected, actual, buckets=buckets)
    return categorical_psi(expected, actual)


def numeric_psi(expected: pd.Series, actual: pd.Series, buckets: int = 10) -> float:
    if expected.nunique() < 3 or actual.nunique() < 3:
        return 0.0

    quantiles = np.linspace(0, 1, buckets + 1)
    bins = np.unique(expected.quantile(quantiles).values)
    if len(bins) < 3:
        return 0.0

    e_counts = pd.cut(expected, bins=bins, include_lowest=True).value_counts(normalize=True)
    a_counts = pd.cut(actual, bins=bins, include_lowest=True).value_counts(normalize=True)
    return _psi_from_distributions(e_counts, a_counts)


def categorical_psi(expected: pd.Series, actual: pd.Series) -> float:
    e_counts = expected.astype(str).fillna("MISSING").value_counts(normalize=True)
    a_counts = actual.astype(str).fillna("MISSING").value_counts(normalize=True)
    return _psi_from_distributions(e_counts, a_counts)


def _psi_from_distributions(expected_dist: pd.Series, actual_dist: pd.Series) -> float:
    expected_dist, actual_dist = expected_dist.align(actual_dist, fill_value=1e-6)
    e = np.clip(expected_dist.values.astype(float), 1e-6, None)
    a = np.clip(actual_dist.values.astype(float), 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_report(expected_df: pd.DataFrame, actual_df: pd.DataFrame, features, buckets=10) -> pd.DataFrame:
    rows = []
    for feature in features:
        val = psi(expected_df[feature], actual_df[feature], buckets=buckets)
        drift_type = "numeric" if pd.api.types.is_numeric_dtype(expected_df[feature]) else "categorical"
        rows.append((feature, drift_type, val, psi_flag(val)))
    out = pd.DataFrame(rows, columns=["feature", "type", "psi", "flag"])
    return out.sort_values("psi", ascending=False).reset_index(drop=True)


def psi_flag(psi_value: float) -> str:
    if psi_value > 0.25:
        return "SEVERE"
    if psi_value > 0.10:
        return "MODERATE"
    return "OK"
