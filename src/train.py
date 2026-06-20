import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from sklearn.frozen import FrozenEstimator
except Exception:
    FrozenEstimator = None

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None

try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None

from .basel import pd_to_rating, proba_to_score
from .calibration import calibrate_model
from .calibration_metrics import calibration_by_rating_band, expected_calibration_error
from .config import CAT_FEATURES, NUM_FEATURES, RANDOM_STATE, TARGET_COL
from .features import CreditFeatureEngineer, engineered_feature_names
from .feature_selection import recursive_feature_elimination, stability_selection, vif_table
from .monotonic import monotonic_policy_table
from .metrics import ks_stat, roc_metrics
from .woe import WOETransformer


def train_models(df: pd.DataFrame, tune_models: bool = True, cv_folds: int = 5):
    y = df[TARGET_COL].astype(int)
    X = df.drop(columns=[TARGET_COL])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    woe = WOETransformer(NUM_FEATURES, CAT_FEATURES, n_bins=10).fit(X_train, y_train)
    Xtr_woe = woe.transform(X_train)
    Xte_woe = woe.transform(X_test)

    lr = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        penalty="l2",
        C=1.0,
        random_state=RANDOM_STATE,
    )
    lr_start = time.perf_counter()
    lr.fit(Xtr_woe, y_train)
    lr_cal = calibrate_model(lr, Xtr_woe, y_train, method="isotonic", cv=cv_folds)
    lr_training_time = time.perf_counter() - lr_start

    lr_pd = lr.predict_proba(Xte_woe)[:, 1]
    lr_cal_pd = lr_cal.predict_proba(Xte_woe)[:, 1]

    engineered = _engineer_split(X_train, X_test)
    scale_pos_weight = _scale_pos_weight(y_train)

    model_entries = [
        _score_model_entry(
            name="Logistic Regression Scorecard",
            estimator=lr,
            y_test=y_test,
            y_prob=lr_pd,
            y_prob_calibrated=lr_cal_pd,
            training_time=lr_training_time,
            interpretable=True,
            production_candidate=True,
        )
    ]

    fitted_models = {"lr_scorecard": lr, "lr_cal": lr_cal}
    best_estimators = {}

    engineered_models = _candidate_models(scale_pos_weight)
    for name, spec in engineered_models.items():
        entry, fitted = _fit_engineered_candidate(
            name=name,
            estimator=spec["estimator"],
            params=spec.get("params"),
            X_train=engineered["X_train"],
            X_test=engineered["X_test"],
            y_train=y_train,
            y_test=y_test,
            tune_models=tune_models,
            cv_folds=cv_folds,
        )
        if entry is not None:
            model_entries.append(entry)
            fitted_models[name] = fitted
            best_estimators[name] = fitted

    leaderboard = pd.DataFrame(model_entries).sort_values(["auc", "ks"], ascending=False).reset_index(drop=True)
    best_predictive = leaderboard.iloc[0]["model"]
    best_interpretable = "Logistic Regression Scorecard"
    leaderboard["best_predictive_model"] = leaderboard["model"] == best_predictive
    leaderboard["best_interpretable_model"] = leaderboard["model"] == best_interpretable
    leaderboard["recommended_production_candidate"] = leaderboard["model"] == best_interpretable

    cv_summary = _cross_validation_summary(Xtr_woe, y_train, cv_folds=cv_folds)
    feature_selection = _feature_selection_summary(woe, Xtr_woe)

    pd_test = lr_cal_pd
    scores = [proba_to_score(p) for p in pd_test]
    ratings = [pd_to_rating(p) for p in pd_test]

    sample_out = X_test.copy()
    sample_out["pd"] = pd_test
    sample_out["score"] = scores
    sample_out["rating"] = ratings
    sample_out["y_true"] = y_test.values

    results = {
        "woe_iv": dict(sorted(woe.iv_.items(), key=lambda kv: kv[1], reverse=True)),
        "lr": {
            "auc": model_entries[0]["auc"],
            "ks": model_entries[0]["ks"],
            "cal_auc": model_entries[0]["calibrated_auc"],
            "cal_ks": model_entries[0]["calibrated_ks"],
            "pr_auc": model_entries[0]["pr_auc"],
            "brier": model_entries[0]["brier"],
            "ece": model_entries[0]["calibration_error"],
        },
        "xgb": _legacy_xgb_result(model_entries),
        "leaderboard": leaderboard,
        "cv_summary": cv_summary,
        "feature_selection": feature_selection,
        "calibration_by_rating": calibration_by_rating_band(y_test, pd_test),
    }

    return {
        "woe": woe,
        "lr": lr,
        "lr_cal": lr_cal,
        "xgb": fitted_models.get("XGBoost"),
        "xgb_cal": None,
        "models": fitted_models,
        "best_estimators": best_estimators,
        "best_predictive_model": best_predictive,
        "recommended_scorecard_model": best_interpretable,
        "feature_engineer": engineered["feature_engineer"],
        "results": results,
        "sample_out": sample_out,
    }


def _engineer_split(X_train, X_test):
    feature_engineer = CreditFeatureEngineer(NUM_FEATURES).fit(X_train)
    train_engineered = feature_engineer.transform(X_train)
    test_engineered = feature_engineer.transform(X_test)
    names = engineered_feature_names(NUM_FEATURES, CAT_FEATURES)
    numeric_cols = [col for col in names["numeric"] if col in train_engineered.columns]
    categorical_cols = [col for col in names["categorical"] if col in train_engineered.columns]
    return {
        "feature_engineer": feature_engineer,
        "X_train": train_engineered,
        "X_test": test_engineered,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
    }


def _candidate_models(scale_pos_weight):
    models = {
        "Random Forest": {
            "estimator": _tabular_pipeline(
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=None,
                    min_samples_leaf=10,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )
            ),
            "params": {
                "model__n_estimators": [150, 250, 400],
                "model__max_depth": [4, 6, 8, None],
                "model__min_samples_leaf": [5, 10, 20],
            },
        },
        "Regularized Logistic Regression": {
            "estimator": _tabular_pipeline(
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=RANDOM_STATE,
                ),
                scale_numeric=True,
            ),
            "params": {
                "model__C": [0.05, 0.1, 0.3, 1.0, 3.0],
                "model__penalty": ["l1", "l2"],
            },
        },
        "Monotonic Gradient Boosting": {
            "estimator": _tabular_pipeline(
                HistGradientBoostingClassifier(
                    max_iter=200,
                    learning_rate=0.05,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                )
            ),
            "params": {
                "model__max_iter": [100, 200, 300],
                "model__learning_rate": [0.03, 0.05, 0.08],
                "model__max_leaf_nodes": [7, 15, 31],
                "model__l2_regularization": [0.1, 1.0, 3.0],
            },
        },
    }

    if XGBClassifier is not None:
        models["XGBoost"] = {
            "estimator": _tabular_pipeline(
                XGBClassifier(
                    n_estimators=300,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    min_child_weight=5,
                    reg_alpha=0.0,
                    reg_lambda=2.0,
                    scale_pos_weight=scale_pos_weight,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    eval_metric="logloss",
                )
            ),
            "params": {
                "model__n_estimators": [150, 300, 500],
                "model__max_depth": [2, 3, 4],
                "model__learning_rate": [0.03, 0.05, 0.08],
                "model__subsample": [0.75, 0.9, 1.0],
                "model__colsample_bytree": [0.75, 0.9, 1.0],
                "model__min_child_weight": [1, 5, 10],
                "model__reg_alpha": [0.0, 0.1, 1.0],
                "model__reg_lambda": [1.0, 2.0, 5.0],
            },
        }

    if LGBMClassifier is not None:
        models["LightGBM"] = {
            "estimator": _tabular_pipeline(
                LGBMClassifier(
                    n_estimators=300,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    reg_alpha=0.0,
                    reg_lambda=2.0,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    verbose=-1,
                )
            ),
            "params": {
                "model__n_estimators": [150, 300, 500],
                "model__max_depth": [2, 3, 4, 6],
                "model__learning_rate": [0.03, 0.05, 0.08],
                "model__subsample": [0.75, 0.9, 1.0],
                "model__colsample_bytree": [0.75, 0.9, 1.0],
                "model__reg_alpha": [0.0, 0.1, 1.0],
                "model__reg_lambda": [1.0, 2.0, 5.0],
            },
        }

    if CatBoostClassifier is not None:
        models["CatBoost"] = {
            "estimator": _tabular_pipeline(
                CatBoostClassifier(
                    iterations=300,
                    depth=4,
                    learning_rate=0.05,
                    l2_leaf_reg=3.0,
                    auto_class_weights="Balanced",
                    random_seed=RANDOM_STATE,
                    verbose=False,
                )
            ),
            "params": {
                "model__iterations": [150, 300, 500],
                "model__depth": [3, 4, 6],
                "model__learning_rate": [0.03, 0.05, 0.08],
                "model__l2_leaf_reg": [1.0, 3.0, 6.0],
            },
        }

    return models


def _tabular_pipeline(model, scale_numeric=False):
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            *([("scaler", StandardScaler())] if scale_numeric else []),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, _make_column_selector("number")),
            ("cat", categorical_transformer, _make_column_selector("category")),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def _make_column_selector(kind):
    if kind == "number":
        return lambda df: [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
    return lambda df: [col for col in df.columns if not pd.api.types.is_numeric_dtype(df[col])]


def _fit_engineered_candidate(name, estimator, params, X_train, X_test, y_train, y_test, tune_models, cv_folds):
    start = time.perf_counter()
    fitted = estimator
    try:
        if tune_models and params:
            search = RandomizedSearchCV(
                estimator,
                param_distributions=params,
                n_iter=min(10, _param_space_size(params)),
                scoring="roc_auc",
                cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE),
                random_state=RANDOM_STATE,
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, y_train)
            fitted = search.best_estimator_
        else:
            fitted.fit(X_train, y_train)

        y_prob = fitted.predict_proba(X_test)[:, 1]
        if FrozenEstimator is not None:
            calibrated = CalibratedClassifierCV(FrozenEstimator(fitted), method="sigmoid")
        else:
            calibrated = CalibratedClassifierCV(fitted, method="sigmoid", cv="prefit")
        calibrated.fit(X_train, y_train)
        y_prob_cal = calibrated.predict_proba(X_test)[:, 1]
        training_time = time.perf_counter() - start
        entry = _score_model_entry(
            name=name,
            estimator=fitted,
            y_test=y_test,
            y_prob=y_prob,
            y_prob_calibrated=y_prob_cal,
            training_time=training_time,
            interpretable=name == "Regularized Logistic Regression",
            production_candidate=False,
        )
        return entry, calibrated
    except Exception:
        return None, None


def _score_model_entry(name, estimator, y_test, y_prob, y_prob_calibrated, training_time, interpretable, production_candidate):
    auc, *_ = roc_metrics(y_test, y_prob)
    cal_auc, *_ = roc_metrics(y_test, y_prob_calibrated)
    return {
        "model": name,
        "auc": auc,
        "ks": ks_stat(y_test, y_prob),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "brier": float(brier_score_loss(y_test, y_prob_calibrated)),
        "calibration_error": expected_calibration_error(y_test, y_prob_calibrated),
        "calibrated_auc": cal_auc,
        "calibrated_ks": ks_stat(y_test, y_prob_calibrated),
        "training_time_sec": float(training_time),
        "interpretable": interpretable,
        "production_candidate": production_candidate,
    }


def _cross_validation_summary(X, y, cv_folds):
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    model = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE)
    oof_pd = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    fold_rows = []
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        fold_pd = model.predict_proba(X.iloc[test_idx])[:, 1]
        fold_rows.append(
            {
                "fold": fold,
                "auc": roc_metrics(y.iloc[test_idx], fold_pd)[0],
                "ks": ks_stat(y.iloc[test_idx], fold_pd),
            }
        )
    folds = pd.DataFrame(fold_rows)
    return {
        "folds": folds,
        "auc_mean": float(folds["auc"].mean()),
        "auc_std": float(folds["auc"].std(ddof=0)),
        "ks_mean": float(folds["ks"].mean()),
        "ks_std": float(folds["ks"].std(ddof=0)),
        "oof_auc": roc_metrics(y, oof_pd)[0],
        "oof_ks": ks_stat(y, oof_pd),
    }


def _feature_selection_summary(woe, Xtr_woe):
    iv_df = pd.DataFrame(list(woe.iv_.items()), columns=["feature", "iv"]).sort_values("iv", ascending=False)
    selected_by_iv = iv_df[iv_df["iv"] >= 0.02]["feature"].tolist()
    corr = Xtr_woe.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    high_corr = [
        {"feature_a": row, "feature_b": col, "correlation": upper.loc[row, col]}
        for row in upper.index
        for col in upper.columns
        if pd.notna(upper.loc[row, col]) and upper.loc[row, col] >= 0.85
    ]
    return {
        "iv_table": iv_df,
        "selected_by_iv": selected_by_iv,
        "high_correlation_pairs": pd.DataFrame(high_corr),
        "vif": vif_table(Xtr_woe),
        "monotonic_policy": monotonic_policy_table(),
        "notes": "RFE and stability selection are available in src.feature_selection for deeper validation runs.",
    }


def _scale_pos_weight(y):
    positives = max(int((y == 1).sum()), 1)
    negatives = max(int((y == 0).sum()), 1)
    return negatives / positives


def _param_space_size(params):
    size = 1
    for values in params.values():
        size *= len(values)
    return size


def _legacy_xgb_result(model_entries):
    for entry in model_entries:
        if entry["model"] == "XGBoost":
            return {
                "auc": entry["auc"],
                "ks": entry["ks"],
                "cal_auc": entry["calibrated_auc"],
                "cal_ks": entry["calibrated_ks"],
            }
    return None
