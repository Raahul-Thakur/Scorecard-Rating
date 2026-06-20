from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CAT_FEATURES, NUM_FEATURES
from src.drift import psi_report
from src.inference import score_customers
from src.plots import (
    model_metrics_frame,
    plot_architecture_diagram,
    plot_calibration,
    plot_default_rate_by_score_band,
    plot_psi_report,
    plot_rating_distribution,
    plot_score_distribution,
)
from src.profit import add_profit_columns
from src.train import train_models

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs" / "demo_assets"


def _save(fig, filename: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    train_path = DATA_DIR / "sample_train.csv"
    score_path = DATA_DIR / "sample_score.csv"
    prod_path = DATA_DIR / "sample_production.csv"

    if not train_path.exists() or not score_path.exists() or not prod_path.exists():
        raise FileNotFoundError("Run `python scripts/generate_sample_data.py` before exporting demo assets.")

    train = pd.read_csv(train_path)
    score = pd.read_csv(score_path)
    prod = pd.read_csv(prod_path)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    artifacts = train_models(train)
    scored = add_profit_columns(score_customers(score, artifacts["woe"], artifacts["lr_cal"]))
    psi_df = psi_report(train[NUM_FEATURES + CAT_FEATURES], prod[NUM_FEATURES + CAT_FEATURES], NUM_FEATURES + CAT_FEATURES)

    metrics = model_metrics_frame(artifacts["results"])
    metrics.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    scored.to_csv(OUTPUT_DIR / "scored_customers.csv", index=False)
    psi_df.to_csv(OUTPUT_DIR / "psi_report.csv", index=False)

    _save(plot_score_distribution(scored), "score_distribution.png")
    _save(plot_rating_distribution(scored), "rating_distribution.png")
    default_rate_fig = plot_default_rate_by_score_band(artifacts["sample_out"])
    if default_rate_fig is not None:
        _save(default_rate_fig, "default_rate_by_score_band.png")
    _save(plot_calibration(artifacts["sample_out"]["y_true"], artifacts["sample_out"]["pd"]), "calibration_plot.png")
    _save(plot_psi_report(psi_df), "psi_report.png")
    _save(plot_architecture_diagram(), "architecture_diagram.png")

    fig, ax = plt.subplots(figsize=(8, 2.2))
    ax.axis("off")
    ax.table(
        cellText=metrics.round(4).astype(str).values,
        colLabels=metrics.columns,
        loc="center",
        cellLoc="center",
    )
    ax.set_title("Model Performance")
    _save(fig, "model_performance.png")

    print(f"Wrote demo assets to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
