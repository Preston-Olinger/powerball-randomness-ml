"""Descriptive statistics, Monte Carlo null simulation, Bayesian posteriors."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import beta

WHITE_P = 5 / 69
RED_P = 1 / 26

def ball_indicators(df: pd.DataFrame, kind: str = "white") -> np.ndarray:
    if kind not in {"white", "red"}:
        raise ValueError(kind)
    n = 69 if kind == "white" else 26
    out = np.zeros((len(df), n), dtype=np.int8)
    if kind == "white":
        for j in range(1, 6):
            vals = df[f"white_ball_{j}"].to_numpy(dtype=int) - 1
            out[np.arange(len(df)), vals] = 1
    else:
        vals = df["powerball"].to_numpy(dtype=int) - 1
        out[np.arange(len(df)), vals] = 1
    return out

def frequency_table(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    arr = ball_indicators(df, kind)
    p = WHITE_P if kind == "white" else RED_P
    return pd.DataFrame({
        "number": np.arange(1, arr.shape[1] + 1),
        "appearances": arr.sum(axis=0),
        "expected": np.full(arr.shape[1], len(df) * p),
        "percent_of_drawings": 100 * arr.mean(axis=0),
    }).sort_values(["appearances", "number"], ascending=[False, True]).reset_index(drop=True)

def monte_carlo_fairness(df: pd.DataFrame, simulations: int = 10000,
                         seed: int = 2026, batch_size: int = 120) -> pd.DataFrame:
    """Simulate complete fair YEARS; never draw duplicate white balls within a draw."""
    if simulations < 1:
        raise ValueError("simulations must be positive")
    w = ball_indicators(df, "white")
    r = ball_indicators(df, "red")
    n = len(df)
    observed = {
        "highest_white_frequency": int(w.sum(axis=0).max()),
        "highest_red_frequency": int(r.sum(axis=0).max()),
        "average_consecutive_white_overlap": float(
            (w[1:] * w[:-1]).sum(axis=1).mean()) if n > 1 else 0.0,
    }
    exceed = {key: 0 for key in observed}
    means = {key: 0.0 for key in observed}
    rng = np.random.default_rng(seed)
    total = 0
    for first in range(0, simulations, batch_size):
        batch = min(batch_size, simulations - first)
        scores = rng.random((batch, n, 69), dtype=np.float32)
        white = np.argpartition(scores, kth=4, axis=2)[:, :, :5]
        red = rng.integers(0, 26, size=(batch, n))
        sim_white_max = np.array([np.bincount(x.ravel(), minlength=69).max() for x in white])
        sim_red_max = np.array([np.bincount(x, minlength=26).max() for x in red])
        if n > 1:
            overlap = (white[:, 1:, :, None] == white[:, :-1, None, :]).sum(axis=(2, 3)).mean(axis=1)
        else:
            overlap = np.zeros(batch)
        sims = dict(zip(observed, (sim_white_max, sim_red_max, overlap)))
        for name, values in sims.items():
            exceed[name] += int(np.count_nonzero(values >= observed[name]))
            means[name] += float(values.sum())
        total += batch
    return pd.DataFrame([{
        "metric": key, "actual_2026": value,
        "fair_simulation_mean": means[key] / total,
        "upper_tail_p": (exceed[key] + 1) / (total + 1),
        "simulation_count": total,
    } for key, value in observed.items()])

def bayesian_snapshot(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """White: Beta(5,64) marginals; red: symmetric Dirichlet(2,...,2)."""
    arr = ball_indicators(df, kind)
    hits = arr.sum(axis=0)
    misses = len(df) - hits
    if kind == "white":
        a = 5 + hits
        b = 64 + misses
        fair = WHITE_P
    elif kind == "red":
        a = 2 + hits
        b = 2 * 25 + misses
        fair = RED_P
    else:
        raise ValueError(kind)
    return pd.DataFrame({
        "number": np.arange(1, arr.shape[1] + 1),
        "appearances": hits, "posterior_mean": a / (a + b),
        "credible_low_95": beta.ppf(0.025, a, b),
        "credible_high_95": beta.ppf(0.975, a, b),
        "fair_probability": fair,
    }).sort_values("posterior_mean", ascending=False).reset_index(drop=True)

def online_bayesian_probabilities(df: pd.DataFrame, indices: np.ndarray, kind: str) -> np.ndarray:
    arr = ball_indicators(df, kind)
    cum = np.vstack((np.zeros((1, arr.shape[1]), dtype=int), np.cumsum(arr, axis=0)))
    idx = np.asarray(indices, dtype=int)
    if kind == "white":
        return (cum[idx] + 5) / (idx[:, None] + 69)
    if kind == "red":
        return (cum[idx] + 2) / (idx[:, None] + 52)
    raise ValueError(kind)
