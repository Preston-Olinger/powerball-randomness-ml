"""Forward-looking XGBoost demonstration, deliberately separate from backtesting.

Usage:
    python -m src.forecast
    python -m src.forecast --offline  # frozen local 2015–2026 data
    python -m src.forecast --offline --allow-stale  # archival replay
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import (COLUMNS, CUTOFF, DATA_URL, fetch_official_results,
                      load_saved, validate_draws)
from src.models import FEATURE_NAMES, _xgb, make_features, normalize_probabilities
from src.statistics import WHITE_P, RED_P, ball_indicators, frequency_table

SEED = 2026
DRAW_WEEKDAYS = {0, 2, 5}  # Monday, Wednesday, Saturday (current schedule)


def next_draw_after(last_date: pd.Timestamp) -> pd.Timestamp:
    """Next scheduled drawing after the latest observed actual drawing."""
    candidate = pd.Timestamp(last_date).normalize() + pd.Timedelta(days=1)
    while candidate.weekday() not in DRAW_WEEKDAYS:
        candidate += pd.Timedelta(days=1)
    return candidate


def build_next_features(
    history: pd.DataFrame, kind: str, target_date: pd.Timestamp
) -> np.ndarray:
    """Same features and ordering as make_features, using only known results."""
    y = ball_indicators(history, kind)
    n_draws, n_balls = y.shape
    if n_draws < 100:
        raise ValueError("At least 100 completed drawings are required")
    target_date = pd.Timestamp(target_date).normalize()
    if target_date <= pd.Timestamp(history.draw_date.iloc[-1]):
        raise ValueError("Target date must be later than the last drawing")
    if target_date.weekday() not in DRAW_WEEKDAYS:
        raise ValueError("Target date is not a scheduled Monday/Wednesday/Saturday draw")
    last_seen = np.where(y == 1, np.arange(n_draws)[:, None], -1).max(axis=0)
    since_seen = np.where(last_seen == -1, n_draws, n_draws - last_seen - 1)
    features = np.column_stack((
        np.arange(1, n_balls + 1),
        *(y[-window:].mean(axis=0) for window in (10, 30, 100)),
        y.mean(axis=0),
        since_seen,
        y[-1],
        np.full(n_balls, target_date.weekday()),
    )).astype(np.float32)
    if features.shape[1] != len(FEATURE_NAMES):
        raise AssertionError("The prediction feature schema has changed")
    return features


def fit_forward_rankings(
    history: pd.DataFrame, kind: str, target_date: pd.Timestamp
) -> pd.DataFrame:
    """Refit fixed model on ALL completed draws, then score next candidates."""
    x_train, y_train, _ = make_features(history, kind, min_history=100)
    x_next = build_next_features(history, kind, target_date)
    model = _xgb(SEED)  # exactly the model family/hyperparameters in backtest
    model.fit(x_train, y_train)
    raw = model.predict_proba(x_next)[:, 1].reshape(1, -1)
    adjusted = normalize_probabilities(raw, kind)[0]
    fair = WHITE_P if kind == "white" else RED_P
    rankings = pd.DataFrame({
        "number": np.arange(1, len(adjusted) + 1, dtype=int),
        "model_estimated_probability": adjusted,
        "fair_lottery_probability": fair,
        "relative_to_fair": adjusted / fair,
    }).sort_values(
        ["model_estimated_probability", "number"], ascending=[False, True]
    ).reset_index(drop=True)
    rankings.insert(0, "rank", np.arange(1, len(rankings) + 1))
    expected_sum = 5.0 if kind == "white" else 1.0
    if not np.isclose(adjusted.sum(), expected_sum, atol=1e-5):
        raise AssertionError("Model score normalization failed")
    return rankings


def select_tickets(
    white_rankings: pd.DataFrame, red_rankings: pd.DataFrame,
    year2026: pd.DataFrame,
) -> pd.DataFrame:
    """Two explainable methods; deterministic lower-number tie breaker."""
    model_white = sorted(white_rankings.head(5).number.astype(int).tolist())
    model_red = int(red_rankings.iloc[0].number)
    freq_white = sorted(frequency_table(year2026, "white").head(5).number.astype(int))
    freq_red = int(frequency_table(year2026, "red").iloc[0].number)
    return pd.DataFrame([
        {
            "method": "XGBoost next-draw ranking",
            **{f"white_{i+1}": v for i, v in enumerate(model_white)},
            "red_powerball": model_red,
            "selection_logic": "Top five white-ball model scores, top red score; refit on completed drawings",
        },
        {
            "method": "2026 frequency baseline (through Dec 21)",
            **{f"white_{i+1}": v for i, v in enumerate(freq_white)},
            "red_powerball": freq_red,
            "selection_logic": "2026 appearance counts; lower ball breaks ties",
        },
    ])


def _plot_rankings(rankings: pd.DataFrame, kind: str, out: Path) -> None:
    ranked = rankings.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(ranked.number.astype(str), ranked.model_estimated_probability * 100)
    benchmark = (WHITE_P if kind == "white" else RED_P) * 100
    ax.axvline(benchmark, color="#C53B36", linestyle="--", label="Fair lottery probability")
    ax.set(xlabel="Model-estimated inclusion probability (%)",
           ylabel="Candidate number", title=f"XGBoost next-draw rankings: {kind} balls")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _plot_tickets(tickets: pd.DataFrame, target_date: pd.Timestamp, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 3.7))
    ax.set_xlim(0, 7.4)
    ax.set_ylim(-0.7, 1.65)
    ax.axis("off")
    for row_index, (_, ticket) in enumerate(tickets.iterrows()):
        y = 1.05 - row_index
        ax.text(0, y + 0.38, ticket["method"], fontsize=12, weight="bold")
        for j in range(5):
            ax.scatter(j + 0.47, y, s=1500, c="#F2F2F2", edgecolors="#53616B", linewidths=1.2)
            ax.text(j + 0.47, y, f"{int(ticket[f'white_{j+1}']):02d}",
                    va="center", ha="center", fontsize=13, weight="bold", color="#222222")
        ax.scatter(5.95, y, s=1500, c="#D52D32")
        ax.text(5.95, y, f"{int(ticket['red_powerball']):02d}",
                va="center", ha="center", fontsize=13, weight="bold", color="white")
    fig.suptitle(f"Demonstration tickets | target drawing {target_date.date()}", fontsize=15)
    fig.text(0.5, 0.015,
             "Educational illustration. Neither selection has demonstrated a jackpot advantage.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(out, dpi=180)
    plt.close(fig)


def run(
    *, offline: bool = False,
    offline_path: Path = Path("data/raw/powerball_2015_2026.csv"),
    output_root: Path = Path("forecast"),
    allow_stale: bool = False,
    as_of_date: pd.Timestamp | None = None,
) -> dict:
    """Generate one prospective forecast from the latest published drawing.

    The historical research project remains frozen at CUTOFF; this module alone
    can read beyond the cutoff. The recorded date is a snapshot, not a promise
    that the live site has published all drawings.
    """
    history = (load_saved(offline_path, cutoff=None) if offline
               else fetch_official_results(cutoff=None))
    validate_draws(history, cutoff=None)
    target = next_draw_after(history.draw_date.max())
    local_today = (pd.Timestamp(as_of_date).normalize() if as_of_date is not None
                   else pd.Timestamp(datetime.now(ZoneInfo("America/New_York")).date()))
    if target < local_today and not allow_stale:
        raise ValueError(
            f"Published data are stale: next drawing after latest known result "
            f"is {target.date()}, but New York local date is {local_today.date()}. "
            f"Refresh the source, or explicitly pass --allow-stale to replay an archival forecast."
        )
    frozen2026 = history[
        (history.draw_date.dt.year == 2026) & (history.draw_date <= CUTOFF)
    ].reset_index(drop=True)
    if len(frozen2026) != 152:
        raise ValueError("The frozen 2026 frequency comparison requires all 152 draws through Dec 21.")

    tables = output_root / "tables"
    figures = output_root / "figures"
    inputs = output_root / "data"
    for path in (tables, figures, inputs):
        path.mkdir(parents=True, exist_ok=True)
    # Write a source snapshot so the displayed probabilities can be reproduced.
    archive = history.copy()
    archive["draw_date"] = archive.draw_date.dt.strftime("%Y-%m-%d")
    archive.to_csv(inputs / "training_snapshot.csv", index=False)

    white = fit_forward_rankings(history, "white", target)
    red = fit_forward_rankings(history, "red", target)
    white.to_csv(tables / "xgboost_white_rankings.csv", index=False)
    red.to_csv(tables / "xgboost_red_rankings.csv", index=False)
    tickets = select_tickets(white, red, frozen2026)
    tickets.to_csv(tables / "demonstration_tickets.csv", index=False)

    _plot_rankings(white, "white", figures / "xgboost_top_white.png")
    _plot_rankings(red, "red", figures / "xgboost_top_red.png")
    _plot_tickets(tickets, target, figures / "ticket_comparison.png")

    summary = {
        "dataset_source": DATA_URL,
        "local_run_date_new_york": local_today.date().isoformat(),
        "latest_published_result_date": history.draw_date.max().date().isoformat(),
        "forecast_target_draw_date": target.date().isoformat(),
        "historical_draws_trained_on": len(history),
        "training_rows_per_candidate_start_after": 100,
        "model": "XGBClassifier binary logistic, fixed hyperparameters from src/models.py",
        "probability_note": "Heuristically mass-normalized XGBoost scores, NOT empirically calibrated probabilities.",
        "data_freshness": "historical replay" if target < local_today else "target is today or later",
        "tickets": tickets.to_dict(orient="records"),
        "white_probability_total": float(white.model_estimated_probability.sum()),
        "red_probability_total": float(red.model_estimated_probability.sum()),
        "warning": "Out-of-sample XGBoost performance did not establish an advantage over fair random.",
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true",
                        help="Use a saved drawing snapshot rather than fetching current results")
    parser.add_argument("--offline-path", type=Path,
                        default=Path("data/raw/powerball_2015_2026.csv"))
    parser.add_argument("--output-root", type=Path, default=Path("forecast"))
    parser.add_argument("--allow-stale", action="store_true",
                        help="Explicit archival replay when the target date is in the past")
    args = parser.parse_args()
    print(json.dumps(run(offline=args.offline, offline_path=args.offline_path,
                         output_root=args.output_root, allow_stale=args.allow_stale), indent=2))
