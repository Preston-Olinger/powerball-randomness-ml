"""Fast tests including a future-data leakage check."""
import numpy as np
import pandas as pd
import pytest
from src.data import COLUMNS, validate_draws
from src.statistics import (ball_indicators, frequency_table, monte_carlo_fairness,
                            bayesian_snapshot, online_bayesian_probabilities)
from src.models import make_features, normalize_probabilities

def fixture_draws(n=130):
    dates = pd.date_range("2024-01-01", periods=4*n, freq="D")
    dates = dates[dates.weekday.isin([0, 2, 5])][:n]
    white = [sorted([(k + i * 7) % 69 + 1 for k in range(5)]) for i in range(n)]
    return pd.DataFrame([[d, *w, (i % 26) + 1] for i, (d, w) in
                         enumerate(zip(dates, white))], columns=COLUMNS)

def test_valid_ranges_and_indicators():
    df = fixture_draws()
    validate_draws(df)
    assert ball_indicators(df, "white").sum() == len(df) * 5
    assert np.all(ball_indicators(df, "white").sum(axis=1) == 5)
    assert np.all(ball_indicators(df, "red").sum(axis=1) == 1)

def test_bayesian_probs_sum_to_required_ball_count():
    df = fixture_draws()
    for kind, total in [("white", 5), ("red", 1)]:
        snap = bayesian_snapshot(df, kind)
        assert np.isclose(snap.posterior_mean.sum(), total)
        history = online_bayesian_probabilities(df, np.array([110, 129]), kind)
        assert np.allclose(history.sum(axis=1), total)

def test_frequency_and_monte_carlo():
    df = fixture_draws(20)
    assert frequency_table(df, "white").appearances.sum() == 100
    sims = monte_carlo_fairness(df, simulations=30, seed=1, batch_size=8)
    assert (sims.upper_tail_p.between(0, 1)).all()
    assert (sims.simulation_count == 30).all()

def test_future_draw_cannot_affect_past_features():
    df = fixture_draws()
    x1, y1, idx1 = make_features(df, "white", min_history=100)
    changed = df.copy()
    changed.loc[120, COLUMNS[1:6]] = [1, 2, 3, 4, 5]
    changed.loc[120, "powerball"] = 26
    x2, y2, idx2 = make_features(changed, "white", min_history=100)
    assert np.array_equal(idx1, idx2)
    assert np.allclose(x1[:21*69], x2[:21*69])
    assert not np.array_equal(y1, y2)

def test_score_normalization():
    rng = np.random.default_rng(4)
    for kind, n, expected in [("white", 69, 5), ("red", 26, 1)]:
        probs = normalize_probabilities(rng.random((10, n)), kind)
        assert np.allclose(probs.sum(axis=1), expected)
        assert probs.min() >= 0 and probs.max() <= 1

def test_detect_duplicate_draw():
    df = fixture_draws(20)
    df.loc[1, "draw_date"] = df.loc[0, "draw_date"]
    with pytest.raises(ValueError):
        validate_draws(df)
