import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.inspection import permutation_importance

from src.config import CAT_FEATURES, NUM_FEATURES, TARGET_COL
from src.drift import psi_report
from src.expected_loss import add_expected_loss
from src.inference import score_customers_with_artifacts
from src.plots import (
    model_metrics_frame,
    plot_architecture_diagram,
    plot_calibration,
    plot_default_rate_by_score_band,
    plot_psi_report,
    plot_rating_distribution,
    plot_score_distribution,
)
from src.profit import add_profit_columns, optimize_approval_cutoff, portfolio_bad_rate_simulation
from src.train import train_models
from src.validation import expected_schema_frame, validate_scoring_schema, validate_training_schema


st.set_page_config(page_title="Credit Risk Scorecard", layout="wide")


def _download_csv(label: str, df: pd.DataFrame, file_name: str) -> None:
    st.download_button(
        label,
        df.to_csv(index=False).encode("utf-8"),
        file_name=file_name,
        mime="text/csv",
        use_container_width=True,
    )


def _show_schema_issue(result) -> None:
    st.error(result.message)
    if result.extra_columns:
        st.caption(f"Extra columns will be ignored where possible: {', '.join(result.extra_columns)}")


st.title("Credit Risk Scorecard")
st.caption("WOE/IV, calibrated PD, internal ratings, expected loss, drift monitoring, and explainability.")

with st.expander("Expected input schema", expanded=False):
    st.dataframe(expected_schema_frame(include_target=True), use_container_width=True)

st.sidebar.header("Data")
train_file = st.sidebar.file_uploader("Training CSV", type=["csv"])
score_file = st.sidebar.file_uploader("Scoring CSV", type=["csv"])
prod_file = st.sidebar.file_uploader("Production CSV for drift", type=["csv"])

st.sidebar.header("Expected Loss")
lgd = st.sidebar.slider("LGD", min_value=0.0, max_value=1.0, value=0.45, step=0.01)
ead = st.sidebar.number_input("EAD", min_value=0.0, value=10000.0, step=500.0)
annual_interest_rate = st.sidebar.slider("Annual revenue rate", min_value=0.0, max_value=0.60, value=0.18, step=0.01)
operating_cost_rate = st.sidebar.slider("Operating cost rate", min_value=0.0, max_value=0.20, value=0.03, step=0.01)

st.sidebar.header("Training")
tune_models = st.sidebar.checkbox("Tune challenger models", value=True)
do_train = st.sidebar.button("Train models", type="primary", use_container_width=True)

if "artifacts" not in st.session_state:
    st.session_state["artifacts"] = None
if "train_df" not in st.session_state:
    st.session_state["train_df"] = None
if "scored_df" not in st.session_state:
    st.session_state["scored_df"] = None
if "psi_df" not in st.session_state:
    st.session_state["psi_df"] = None

if train_file is None:
    st.info("Upload a training CSV to begin, or generate demo files with `python scripts/generate_sample_data.py`.")
    st.pyplot(plot_architecture_diagram())
    st.stop()

train_df = pd.read_csv(train_file)
st.session_state["train_df"] = train_df
schema_result = validate_training_schema(train_df)
if not schema_result.ok:
    _show_schema_issue(schema_result)
    st.stop()

if do_train:
    with st.spinner("Training Logistic Regression and optional XGBoost models..."):
        st.session_state["artifacts"] = train_models(train_df, tune_models=tune_models)
    st.success("Training complete.")

artifacts = st.session_state["artifacts"]
if artifacts is None:
    st.subheader("Training data preview")
    st.dataframe(train_df.head(25), use_container_width=True)
    st.info("Schema validation passed. Click `Train models` in the sidebar to build the scorecard.")
    st.stop()

train_tab, score_tab, drift_tab, explain_tab = st.tabs(["Train", "Score", "Drift", "Explainability"])

with train_tab:
    metrics_df = model_metrics_frame(artifacts["results"])

    st.subheader("Benchmarking leaderboard")
    st.dataframe(metrics_df, use_container_width=True)
    st.caption(
        "Calibrated Logistic Regression is the default scorecard model because it is easier to explain, audit, "
        "and translate into risk policy. XGBoost is included as a performance benchmark when available."
    )
    st.info(
        f"Best predictive model: {artifacts['best_predictive_model']}. "
        f"Recommended interpretable scorecard: {artifacts['recommended_scorecard_model']}."
    )

    best_row = metrics_df.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("LR AUC", f"{artifacts['results']['lr']['auc']:.4f}")
    c2.metric("LR KS", f"{artifacts['results']['lr']['ks']:.4f}")
    c3.metric("Best model", str(best_row["model"]))
    c4.metric("Best AUC", f"{best_row['auc']:.4f}")

    st.subheader("Cross-validation stability")
    cv_summary = artifacts["results"]["cv_summary"]
    cv_cols = st.columns(4)
    cv_cols[0].metric("CV AUC mean", f"{cv_summary['auc_mean']:.4f}")
    cv_cols[1].metric("CV AUC std", f"{cv_summary['auc_std']:.4f}")
    cv_cols[2].metric("CV KS mean", f"{cv_summary['ks_mean']:.4f}")
    cv_cols[3].metric("OOF AUC", f"{cv_summary['oof_auc']:.4f}")
    st.dataframe(cv_summary["folds"], use_container_width=True)

    st.subheader("Top WOE/IV features")
    iv_df = pd.DataFrame(list(artifacts["results"]["woe_iv"].items()), columns=["feature", "iv"]).head(20)
    st.dataframe(iv_df, use_container_width=True)

    st.subheader("Feature selection diagnostics")
    feature_selection = artifacts["results"]["feature_selection"]
    fs1, fs2 = st.columns(2)
    with fs1:
        st.write("IV-selected features")
        st.dataframe(pd.DataFrame({"feature": feature_selection["selected_by_iv"]}), use_container_width=True)
        st.write("Variance inflation factor")
        st.dataframe(feature_selection["vif"].head(15), use_container_width=True)
    with fs2:
        st.write("High-correlation pairs")
        corr_pairs = feature_selection["high_correlation_pairs"]
        if corr_pairs.empty:
            st.info("No feature pairs exceeded the correlation threshold.")
        else:
            st.dataframe(corr_pairs, use_container_width=True)
        st.write("Monotonic risk policy")
        st.dataframe(feature_selection["monotonic_policy"], use_container_width=True)

    st.subheader("Scored validation sample")
    sample_out = add_profit_columns(
        artifacts["sample_out"],
        lgd=lgd,
        ead=ead,
        annual_interest_rate=annual_interest_rate,
        operating_cost_rate=operating_cost_rate,
    )
    st.dataframe(sample_out.head(50), use_container_width=True)

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.pyplot(plot_score_distribution(sample_out))
    with chart_col2:
        st.pyplot(plot_rating_distribution(sample_out))

    chart_col3, chart_col4 = st.columns(2)
    with chart_col3:
        band_fig = plot_default_rate_by_score_band(sample_out)
        if band_fig is not None:
            st.pyplot(band_fig)
    with chart_col4:
        st.pyplot(plot_calibration(sample_out["y_true"], sample_out["pd"]))

    st.subheader("Calibration by rating band")
    st.dataframe(artifacts["results"]["calibration_by_rating"], use_container_width=True)

    st.subheader("Profit and cutoff optimization")
    cutoff_df = optimize_approval_cutoff(sample_out)
    bad_rate_df = portfolio_bad_rate_simulation(sample_out)
    p1, p2 = st.columns(2)
    with p1:
        st.write("Best approval cutoffs by expected profit")
        st.dataframe(cutoff_df.head(10), use_container_width=True)
    with p2:
        st.write("Portfolio bad-rate simulation")
        st.dataframe(bad_rate_df, use_container_width=True)

    d1, d2, d3 = st.columns(3)
    with d1:
        _download_csv("Download model metrics", metrics_df, "model_metrics.csv")
    with d2:
        _download_csv("Download scored validation sample", sample_out, "scored_sample.csv")
    with d3:
        _download_csv("Download cutoff simulation", cutoff_df, "approval_cutoff_simulation.csv")

with score_tab:
    st.subheader("Score new customers")
    available_models = ["Logistic Regression Scorecard"] + [
        model
        for model in metrics_df["model"].tolist()
        if model != "Logistic Regression Scorecard" and model in artifacts["models"]
    ]
    default_model_index = (
        available_models.index(artifacts["best_predictive_model"])
        if artifacts["best_predictive_model"] in available_models
        else 0
    )
    scoring_model = st.selectbox(
        "Scoring model",
        options=available_models,
        index=default_model_index,
        help="Use the best predictive model for higher AUC, or the scorecard model for interpretability.",
    )

    if score_file is None:
        st.info("Upload a scoring CSV with feature columns only.")
    else:
        score_df = pd.read_csv(score_file)
        score_schema = validate_scoring_schema(score_df)
        if not score_schema.ok:
            _show_schema_issue(score_schema)
        else:
            scoring_input = score_df.drop(columns=[TARGET_COL], errors="ignore")
            scored = score_customers_with_artifacts(scoring_input, artifacts, scoring_model)
            scored = add_profit_columns(
                scored,
                lgd=lgd,
                ead=ead,
                annual_interest_rate=annual_interest_rate,
                operating_cost_rate=operating_cost_rate,
            )
            st.session_state["scored_df"] = scored
            st.caption(f"Scored with: {scoring_model}")
            st.dataframe(scored, use_container_width=True)

            c1, c2 = st.columns(2)
            with c1:
                st.pyplot(plot_score_distribution(scored))
            with c2:
                st.pyplot(plot_rating_distribution(scored))
            cutoff_df = optimize_approval_cutoff(scored)
            st.subheader("Approval cutoff optimization")
            st.dataframe(cutoff_df.head(10), use_container_width=True)
            _download_csv("Download scored customers", scored, "scored_customers.csv")

with drift_tab:
    st.subheader("Drift monitoring")
    if prod_file is None:
        st.info("Upload a production CSV to compare against the training baseline.")
    else:
        prod_df = pd.read_csv(prod_file)
        prod_schema = validate_scoring_schema(prod_df)
        if not prod_schema.ok:
            _show_schema_issue(prod_schema)
        else:
            common_features = [f for f in (NUM_FEATURES + CAT_FEATURES) if f in train_df.columns and f in prod_df.columns]
            psi_df = psi_report(train_df[common_features], prod_df[common_features], common_features, buckets=10)
            st.session_state["psi_df"] = psi_df
            st.dataframe(psi_df, use_container_width=True)
            st.pyplot(plot_psi_report(psi_df))

            severe = int((psi_df["flag"] == "SEVERE").sum())
            moderate = int((psi_df["flag"] == "MODERATE").sum())
            st.info(f"PSI summary: severe={severe}, moderate={moderate}")
            _download_csv("Download PSI report", psi_df, "psi_report.csv")

with explain_tab:
    st.subheader("Explainability")
    st.pyplot(plot_architecture_diagram())

    explain_model_name = artifacts["best_predictive_model"]
    st.caption(f"Explaining model: {explain_model_name}")

    try:
        model = artifacts["models"].get(explain_model_name)
        if model is None:
            raise ValueError(f"Model is unavailable: {explain_model_name}")

        X_explain = train_df.drop(columns=[TARGET_COL]).sample(min(700, len(train_df)), random_state=42)
        y_explain = train_df.loc[X_explain.index, TARGET_COL].astype(int)
        X_engineered = artifacts["feature_engineer"].transform(X_explain)

        st.write("Permutation importance")
        perm = permutation_importance(
            model,
            X_engineered,
            y_explain,
            scoring="roc_auc",
            n_repeats=5,
            random_state=42,
            n_jobs=-1,
        )
        importance_df = (
            pd.DataFrame(
                {
                    "feature": X_engineered.columns,
                    "importance_mean": perm.importances_mean,
                    "importance_std": perm.importances_std,
                }
            )
            .sort_values("importance_mean", ascending=False)
            .head(20)
        )
        st.dataframe(importance_df, use_container_width=True)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(importance_df["feature"][::-1], importance_df["importance_mean"][::-1], color="#2563eb")
        ax.set_title("Top permutation importances")
        ax.set_xlabel("AUC decrease when shuffled")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        if explain_model_name in {"XGBoost", "LightGBM", "CatBoost"}:
            try:
                import shap

                underlying = model
                if hasattr(model, "estimator"):
                    underlying = model.estimator
                if hasattr(underlying, "estimator"):
                    underlying = underlying.estimator
                fitted_pipeline = underlying
                preprocessed = fitted_pipeline.named_steps["preprocess"].transform(X_engineered)
                fitted_model = fitted_pipeline.named_steps["model"]
                explainer = shap.Explainer(fitted_model, preprocessed[:200])
                shap_values = explainer(preprocessed[:200])
                st.write("SHAP importance")
                shap.plots.bar(shap_values, max_display=15, show=False)
                shap_fig = plt.gcf()
                st.pyplot(shap_fig)
                plt.close(shap_fig)
            except Exception as exc:
                st.info(f"SHAP is unavailable for this fitted wrapper, so permutation importance is shown instead. Details: {exc}")
    except Exception as exc:
        st.warning(f"Explainability failed: {exc}")
