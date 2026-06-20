import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .config import RANDOM_STATE


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    numeric = X.select_dtypes(include=[np.number]).fillna(0)
    rows = []
    for col in numeric.columns:
        other_cols = [c for c in numeric.columns if c != col]
        if not other_cols:
            rows.append({"feature": col, "vif": 1.0})
            continue
        model = LinearRegression().fit(numeric[other_cols], numeric[col])
        r2 = model.score(numeric[other_cols], numeric[col])
        vif = np.inf if r2 >= 0.999 else 1 / max(1 - r2, 1e-6)
        rows.append({"feature": col, "vif": float(vif)})
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


def recursive_feature_elimination(X: pd.DataFrame, y: pd.Series, n_features_to_select=None) -> pd.DataFrame:
    numeric = X.select_dtypes(include=[np.number]).fillna(0)
    if n_features_to_select is None:
        n_features_to_select = max(1, min(10, numeric.shape[1] // 2))
    estimator = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE)
    selector = RFE(estimator, n_features_to_select=n_features_to_select)
    selector.fit(numeric, y)
    return pd.DataFrame(
        {
            "feature": numeric.columns,
            "selected": selector.support_,
            "rank": selector.ranking_,
        }
    ).sort_values(["selected", "rank"], ascending=[False, True])


def stability_selection(X: pd.DataFrame, y: pd.Series, cv_folds=5) -> pd.DataFrame:
    numeric = X.select_dtypes(include=[np.number]).fillna(0)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    counts = pd.Series(0, index=numeric.columns, dtype=float)
    base = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE)
    for train_idx, _ in cv.split(numeric, y):
        model = clone(base).fit(numeric.iloc[train_idx], y.iloc[train_idx])
        coefs = pd.Series(np.abs(model.coef_[0]), index=numeric.columns)
        selected = coefs[coefs >= coefs.median()].index
        counts.loc[selected] += 1
    return (
        pd.DataFrame({"feature": counts.index, "selection_rate": counts.values / cv_folds})
        .sort_values("selection_rate", ascending=False)
        .reset_index(drop=True)
    )


def shap_feature_importance(model, X_sample: pd.DataFrame, max_display=20):
    try:
        import shap
    except Exception:
        return pd.DataFrame(columns=["feature", "mean_abs_shap"])

    explainer = shap.Explainer(model, X_sample)
    values = explainer(X_sample)
    mean_abs = np.abs(values.values).mean(axis=0)
    return (
        pd.DataFrame({"feature": X_sample.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .head(max_display)
        .reset_index(drop=True)
    )
