import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, numeric_features=None, cap_quantiles=(0.01, 0.99)):
        self.numeric_features = list(numeric_features or [])
        self.cap_quantiles = cap_quantiles
        self.cap_bounds_ = {}
        self.output_columns_ = None

    def fit(self, X, y=None):
        X_eng = self._derive_features(X.copy())
        for col in self._numeric_columns(X_eng):
            lo = X_eng[col].quantile(self.cap_quantiles[0])
            hi = X_eng[col].quantile(self.cap_quantiles[1])
            self.cap_bounds_[col] = (lo, hi)
        self.output_columns_ = list(self._cap_and_encode(X_eng).columns)
        return self

    def transform(self, X):
        X_eng = self._derive_features(X.copy())
        X_eng = self._cap_and_encode(X_eng)
        for col in self.output_columns_:
            if col not in X_eng.columns:
                X_eng[col] = 0
        return X_eng[self.output_columns_]

    def _derive_features(self, X):
        for col in self.numeric_features:
            if col in X.columns:
                X[f"{col}_missing"] = X[col].isna().astype(int)

        if "monthly_income" in X.columns and "credit_utilization" in X.columns:
            estimated_limit = X["monthly_income"].fillna(X["monthly_income"].median()) * 0.8
            X["total_monthly_debt"] = X.get("total_monthly_debt", estimated_limit * X["credit_utilization"].fillna(0))
            X["debt_to_income"] = X["total_monthly_debt"] / X["monthly_income"].replace(0, np.nan)

        if "credit_utilization" in X.columns:
            X["utilization_band"] = pd.cut(
                X["credit_utilization"],
                bins=[-np.inf, 0.30, 0.60, 0.80, np.inf],
                labels=["low", "medium", "high", "very_high"],
            ).astype(str)
            X["high_utilization_flag"] = (X["credit_utilization"] >= 0.80).astype(int)

        if "monthly_income" in X.columns:
            X["income_band"] = pd.cut(
                X["monthly_income"],
                bins=[-np.inf, 25000, 50000, 100000, np.inf],
                labels=["low", "mid", "upper_mid", "high"],
            ).astype(str)

        if "num_complaints" in X.columns and "account_age_months" in X.columns:
            X["complaints_per_account_age"] = X["num_complaints"] / X["account_age_months"].clip(lower=1)

        if "payment_delay_days" in X.columns and "account_age_months" in X.columns:
            X["delay_per_month_active"] = X["payment_delay_days"] / X["account_age_months"].clip(lower=1)
            X["recent_delinquency_flag"] = (X["payment_delay_days"] >= 30).astype(int)

        if "credit_utilization" in X.columns and "payment_delay_days" in X.columns:
            X["utilization_delay_interaction"] = X["credit_utilization"] * X["payment_delay_days"]

        if "credit_utilization" in X.columns and "account_age_months" in X.columns:
            X["utilization_tenure_interaction"] = X["credit_utilization"] * np.log1p(X["account_age_months"])

        if "payment_delay_days" in X.columns:
            X["payment_delay_trend_3m"] = X.get("payment_delay_trend_3m", X["payment_delay_days"] * 0.08)

        if "credit_utilization" in X.columns:
            X["utilization_trend_3m"] = X.get("utilization_trend_3m", X["credit_utilization"] - X["credit_utilization"].median())

        return X.replace([np.inf, -np.inf], np.nan)

    def _cap_and_encode(self, X):
        for col, (lo, hi) in self.cap_bounds_.items():
            if col in X.columns:
                X[col] = X[col].clip(lo, hi)

        for col in self._numeric_columns(X):
            X[col] = X[col].fillna(X[col].median())

        cat_cols = [col for col in X.columns if X[col].dtype == "object" or str(X[col].dtype) == "category"]
        for col in cat_cols:
            X[col] = X[col].fillna("MISSING").astype(str)
        return X

    @staticmethod
    def _numeric_columns(X):
        return [col for col in X.columns if pd.api.types.is_numeric_dtype(X[col])]


def engineered_feature_names(base_numeric, base_categorical):
    return {
        "numeric": list(base_numeric)
        + [
            "total_monthly_debt",
            "debt_to_income",
            "high_utilization_flag",
            "complaints_per_account_age",
            "delay_per_month_active",
            "recent_delinquency_flag",
            "utilization_delay_interaction",
            "utilization_tenure_interaction",
            "payment_delay_trend_3m",
            "utilization_trend_3m",
        ]
        + [f"{col}_missing" for col in base_numeric],
        "categorical": list(base_categorical) + ["utilization_band", "income_band"],
    }
