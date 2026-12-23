"""Run the full frozen Powerball research study.

Run: python -m src.pipeline --simulations 10000
Offline: python -m src.pipeline --offline --simulations 1000
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data import fetch_official_results, validate_draws, save_datasets, load_saved, DATA_URL
from src.statistics import frequency_table, monte_carlo_fairness, bayesian_snapshot
from src.models import model_comparison

def draw_frequency_chart(table: pd.DataFrame, kind: str, path: Path) -> None:
    ordered = table.sort_values("number")
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.bar(ordered.number, ordered.appearances, width=0.83)
    ax.axhline(ordered.expected.iloc[0], linestyle="--",
               linewidth=1.3, label="Fair-lottery expectation")
    ax.set(xlabel="Ball number", ylabel="Drawings containing this ball",
           title=f"2026 {kind.capitalize()} Powerball frequency")
    ax.legend()
    ax.grid(axis="y", alpha=0.18)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)

def draw_model_chart(scores: pd.DataFrame, kind: str, path: Path) -> None:
    subset = scores[scores.ball_type == kind]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.bar(subset.model, subset.brier)
    ax.set(ylabel="Brier score (lower is better)",
           title=f"2026 out-of-sample probability accuracy: {kind}")
    ax.grid(axis="y", alpha=0.18)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)

def run(data_root: Path = Path("data"), output_root: Path = Path("reports"),
        simulations: int = 10000, offline: bool = False) -> dict:
    raw_path = data_root / "raw" / "powerball_2015_2026.csv"
    year_path = data_root / "processed" / "powerball_2026.csv"
    if offline:
        df = load_saved(raw_path)
    else:
        df = fetch_official_results()
    validate_draws(df, require_complete_2026=True)
    save_datasets(df, raw_path, year_path)

    tables = output_root / "tables"
    figures = output_root / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    year = df[df.draw_date.dt.year == 2026].reset_index(drop=True)
    training = df[df.draw_date.dt.year <= 2025].reset_index(drop=True)
    frequencies = {}
    for kind in ("white", "red"):
        table = frequency_table(year, kind)
        table.to_csv(tables / f"2026_{kind}_frequency.csv", index=False)
        draw_frequency_chart(table, kind, figures / f"2026_{kind}_frequency.png")
        frequencies[kind] = table
        bayesian_snapshot(training, kind).to_csv(
            tables / f"bayesian_{kind}_through_2025.csv", index=False
        )

    monte = monte_carlo_fairness(year, simulations=simulations)
    monte.to_csv(tables / "monte_carlo_2026.csv", index=False)
    scores, importances = model_comparison(df)
    scores.to_csv(tables / "model_scores_2026.csv", index=False)
    importances.to_csv(tables / "xgboost_feature_importances.csv", index=False)
    for kind in ("white", "red"):
        draw_model_chart(scores, kind, figures / f"2026_{kind}_model_brier.png")
    meta = {
        "source": DATA_URL,
        "first_draw": df.draw_date.min().date().isoformat(),
        "last_draw": df.draw_date.max().date().isoformat(),
        "all_current_matrix_drawings": len(df),
        "drawings_2026": len(year),
        "monte_carlo_simulations": simulations,
        "white_top_five_2026": frequencies["white"].head(5)[["number", "appearances"]].to_dict("records"),
        "red_top_five_2026": frequencies["red"].head(5)[["number", "appearances"]].to_dict("records"),
        "methodology": "2025 validation; models refit through 2025; 2026 chronological holdout",
        "caveat": "No statistically sound result guarantees future lottery prediction.",
    }
    (output_root / "run_summary.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return meta

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true",
                        help="Use already-downloaded data/raw/powerball_2015_2026.csv")
    parser.add_argument("--simulations", type=int, default=10000)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("reports"))
    args = parser.parse_args()
    print(json.dumps(run(args.data_root, args.output_root,
                         args.simulations, args.offline), indent=2))
