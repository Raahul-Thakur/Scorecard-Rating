import numpy as np
import pandas as pd

def _safe_log(x, eps=1e-12):
    return np.log(np.clip(x, eps, None))

def woe_iv_numeric(x: pd.Series, y: pd.Series, n_bins: int = 10):
    """
    Returns:
      - bin_edges: list of edges
      - woe_map: dict(bin_index -> woe)
      - iv: float
      - table: dataframe with bin stats
    """
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    if df["x"].nunique() < 3:
        # Too few unique values -> treat as categorical via value bins
        return woe_iv_categorical(df["x"].astype(str), df["y"])

    # quantile bins; duplicates='drop' prevents failures when repeated quantiles
    df["bin"], bin_edges = pd.qcut(df["x"], q=min(n_bins, df["x"].nunique()), retbins=True, duplicates="drop")
    grp = df.groupby("bin", observed=True)["y"]

    bad = grp.sum()
    total = grp.count()
    good = total - bad

    bad_rate = bad / bad.sum()
    good_rate = good / good.sum()

    woe = _safe_log(good_rate) - _safe_log(bad_rate)
    iv = ((good_rate - bad_rate) * woe).sum()

    table = pd.DataFrame({
        "total": total,
        "good": good,
        "bad": bad,
        "good_rate": good_rate,
        "bad_rate": bad_rate,
        "woe": woe
    }).reset_index()

    # Map bin intervals to woe
    # We'll use IntervalIndex matching at transform time
    woe_map = dict(zip(table["bin"], table["woe"]))

    return bin_edges.tolist(), woe_map, float(iv), table

def woe_iv_categorical(x: pd.Series, y: pd.Series, min_count: int = 30):
    df = pd.DataFrame({"x": x.astype(str), "y": y}).fillna("MISSING")
    vc = df["x"].value_counts()
    df["x"] = df["x"].where(df["x"].isin(vc[vc >= min_count].index), other="OTHER")

    grp = df.groupby("x")["y"]
    bad = grp.sum()
    total = grp.count()
    good = total - bad

    bad_rate = bad / bad.sum()
    good_rate = good / good.sum()

    woe = _safe_log(good_rate) - _safe_log(bad_rate)
    iv = ((good_rate - bad_rate) * woe).sum()

    table = pd.DataFrame({
        "cat": total.index,
        "total": total.values,
        "good": good.values,
        "bad": bad.values,
        "good_rate": good_rate.values,
        "bad_rate": bad_rate.values,
        "woe": woe.values
    })

    woe_map = dict(zip(table["cat"], table["woe"]))
    return None, woe_map, float(iv), table

class WOETransformer:
    """
    Fit WOE mappings and transform dataset into WOE features.
    """
    def __init__(self, num_features, cat_features=None, n_bins=10):
        self.num_features = list(num_features)
        self.cat_features = list(cat_features or [])
        self.n_bins = n_bins
        self.bin_edges_ = {}
        self.woe_maps_ = {}
        self.iv_ = {}

    def fit(self, X: pd.DataFrame, y: pd.Series):
        for f in self.num_features:
            edges, wmap, iv, _ = woe_iv_numeric(X[f], y, n_bins=self.n_bins)
            self.bin_edges_[f] = edges
            self.woe_maps_[f] = wmap
            self.iv_[f] = iv

        for f in self.cat_features:
            edges, wmap, iv, _ = woe_iv_categorical(X[f], y)
            self.bin_edges_[f] = edges
            self.woe_maps_[f] = wmap
            self.iv_[f] = iv
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = pd.DataFrame(index=X.index)

        # Numeric: cut using stored edges, map interval -> woe
        for f in self.num_features:
            edges = self.bin_edges_[f]
            wmap = self.woe_maps_[f]
            # If edges missing (degenerate), fallback
            if edges is None or len(edges) < 3:
                X_out[f"{f}_woe"] = 0.0
                continue
            binned = pd.cut(X[f], bins=edges, include_lowest=True)
            X_out[f"{f}_woe"] = binned.map(wmap).astype(float).fillna(0.0)

        # Categorical: map category -> woe
        for f in self.cat_features:
            wmap = self.woe_maps_[f]
            X_out[f"{f}_woe"] = X[f].astype(str).fillna("MISSING").map(wmap).astype(float).fillna(0.0)

        return X_out
