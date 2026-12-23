"""Regression tests for the forward-only prediction pipeline."""
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import COLUMNS, CUTOFF, parse_official_csv
from src.models import make_features
from src.forecast import (
    build_next_features, fit_forward_rankings, next_draw_after, select_tickets
)


def synthetic_draws(n=135):
    dates = pd.date_range("2024-01-01", periods=4*n, freq="D")
    dates = dates[dates.weekday.isin([0, 2, 5])][:n]
    rows = []
    for i, date in enumerate(dates):
        white = sorted(((i * 3 + j * 11) % 69) + 1 for j in range(5))
        rows.append([date, *white, (i % 26) + 1])
    return pd.DataFrame(rows, columns=COLUMNS)


def test_next_draw_schedule():
    assert str(next_draw_after(pd.Timestamp("2026-12-21")).date()) == "2026-12-23"
    assert str(next_draw_after(pd.Timestamp("2026-12-23")).date()) == "2026-12-26"
    assert str(next_draw_after(pd.Timestamp("2026-12-26")).date()) == "2026-12-28"


@pytest.mark.parametrize("kind,n_candidates", [("white", 69), ("red", 26)])
def test_features_same_as_historical_holdout(kind, n_candidates):
    draws = synthetic_draws()
    x_historical, y, indices = make_features(draws, kind)
    assert indices[-1] == len(draws) - 1
    x_next = build_next_features(draws.iloc[:-1], kind, draws.iloc[-1].draw_date)
    np.testing.assert_array_equal(x_next, x_historical[-n_candidates:])


def test_forward_features_cannot_use_target_or_future():
    draws = synthetic_draws()
    last = draws.draw_date.iloc[-1]
    x1 = build_next_features(draws.iloc[:-1], "white", last)
    altered = draws.copy()
    altered.loc[len(draws) - 1, COLUMNS[1:6]] = [1, 2, 3, 4, 5]
    x2 = build_next_features(altered.iloc[:-1], "white", last)
    np.testing.assert_array_equal(x1, x2)


def test_dynamic_source_does_not_change_frozen_2026_data():
    data = StringIO(
        "draw_date,winning_numbers\n"
        "2026-12-21T00:00:00.000,03 12 25 42 64 14\n"
        "2026-12-23T00:00:00.000,04 14 28 47 65 09\n"
    )
    frozen = parse_official_csv(data)
    assert frozen.draw_date.max() == CUTOFF
    dynamic = parse_official_csv(StringIO(
        "draw_date,winning_numbers\n"
        "2026-12-21T00:00:00.000,03 12 25 42 64 14\n"
        "2026-12-23T00:00:00.000,04 14 28 47 65 09\n"
    ), cutoff=None)
    assert len(dynamic) == 2


@pytest.mark.parametrize("kind,n_candidates,total", [
    ("white", 69, 5.0), ("red", 26, 1.0),
])
def test_predictions_produce_rankings(kind, n_candidates, total):
    draws = synthetic_draws()
    target = next_draw_after(draws.draw_date.iloc[-1])
    rankings = fit_forward_rankings(draws, kind, target)
    assert len(rankings) == n_candidates
    assert rankings.number.is_unique
    assert rankings["rank"].tolist() == list(range(1, n_candidates + 1))
    assert np.isclose(rankings.model_estimated_probability.sum(), total)
    assert rankings.model_estimated_probability.between(0, 1).all()
    assert rankings.model_estimated_probability.is_monotonic_decreasing


def test_both_tickets_have_valid_ranges():
    white = pd.DataFrame({
        "number": [69, 2, 33, 12, 56] + list(range(1, 6)),
        "model_estimated_probability": np.linspace(.09, .04, 10),
    })
    red = pd.DataFrame({"number": [14], "model_estimated_probability": [.05]})
    sample = synthetic_draws(20)
    tickets = select_tickets(white, red, sample)
    assert len(tickets) == 2
    for _, row in tickets.iterrows():
        balls = [int(row[f"white_{j}"]) for j in range(1, 6)]
        assert balls == sorted(set(balls))
        assert all(1 <= v <= 69 for v in balls)
        assert 1 <= row.red_powerball <= 26
