import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve


def model_metrics_frame(results: dict) -> pd.DataFrame:
    if "leaderboard" in results:
        return results["leaderboard"].copy()

    rows = [
        {
            "model": "Logistic Regression",
            "auc": results["lr"]["auc"],
            "ks": results["lr"]["ks"],
            "calibrated_auc": results["lr"]["cal_auc"],
            "calibrated_ks": results["lr"]["cal_ks"],
            "recommended_for_scorecard": True,
        }
    ]
    if results.get("xgb") is not None:
        rows.append(
            {
                "model": "XGBoost",
                "auc": results["xgb"]["auc"],
                "ks": results["xgb"]["ks"],
                "calibrated_auc": results["xgb"]["cal_auc"],
                "calibrated_ks": results["xgb"]["cal_ks"],
                "recommended_for_scorecard": False,
            }
        )
    return pd.DataFrame(rows)


def plot_score_distribution(scored: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(scored["score"], bins=20, color="#2563eb", alpha=0.82, edgecolor="white")
    ax.set_title("Score Distribution")
    ax.set_xlabel("Score")
    ax.set_ylabel("Customers")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_rating_distribution(scored: pd.DataFrame):
    order = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC/C"]
    counts = scored["rating"].value_counts().reindex(order).dropna()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(counts.index, counts.values, color="#0f766e")
    ax.set_title("Rating Tier Distribution")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Customers")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_default_rate_by_score_band(scored: pd.DataFrame):
    if "y_true" not in scored.columns:
        return None
    bands = pd.cut(scored["score"], bins=[299, 450, 550, 650, 750, 900], include_lowest=True)
    grouped = scored.groupby(bands, observed=True)["y_true"].mean()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(grouped.index.astype(str), grouped.values, color="#b45309")
    ax.set_title("Observed Default Rate By Score Band")
    ax.set_xlabel("Score band")
    ax.set_ylabel("Default rate")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_calibration(y_true, y_prob):
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(mean_pred, frac_pos, marker="o", color="#2563eb", label="Model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Perfect calibration")
    ax.set_title("Calibration Plot")
    ax.set_xlabel("Mean predicted PD")
    ax.set_ylabel("Observed default rate")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_psi_report(psi_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = psi_df["flag"].map({"OK": "#0f766e", "MODERATE": "#b45309", "SEVERE": "#b91c1c"}).fillna("#64748b")
    ax.barh(psi_df["feature"], psi_df["psi"], color=colors)
    ax.axvline(0.10, linestyle="--", color="#b45309", linewidth=1)
    ax.axvline(0.25, linestyle="--", color="#b91c1c", linewidth=1)
    ax.set_title("PSI Drift Report")
    ax.set_xlabel("PSI")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_architecture_diagram():
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis("off")
    steps = [
        "Input data",
        "WOE/IV",
        "Model training",
        "Calibration",
        "Score/rating",
        "Drift monitoring",
        "Explainability",
    ]
    x_positions = [i / (len(steps) - 1) for i in range(len(steps))]
    for idx, (x, label) in enumerate(zip(x_positions, steps)):
        ax.text(
            x,
            0.55,
            label,
            ha="center",
            va="center",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8fafc", "edgecolor": "#2563eb"},
            transform=ax.transAxes,
        )
        if idx < len(steps) - 1:
            ax.annotate(
                "",
                xy=(x_positions[idx + 1] - 0.06, 0.55),
                xytext=(x + 0.06, 0.55),
                arrowprops={"arrowstyle": "->", "color": "#334155", "lw": 1.5},
                xycoords=ax.transAxes,
            )
    fig.tight_layout()
    return fig
