"""Leakage-safe candidate-level XGBoost versus Bayesian and fair baselines."""
from __future__ import annotations
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from src.statistics import ball_indicators, online_bayesian_probabilities, WHITE_P, RED_P

FEATURE_NAMES = [
    "candidate_number", "last_10_rate", "last_30_rate", "last_100_rate",
    "cumulative_rate", "draws_since_seen", "in_previous_draw", "draw_weekday"
]

def make_features(df: pd.DataFrame, kind: str, min_history: int = 100):
    """Features at draw t use ONLY earlier draws; rows are grouped by draw."""
    y = ball_indicators(df, kind)
    dates = pd.to_datetime(df.draw_date)
    n_draws, n_balls = y.shape
    cumulative = np.vstack([np.zeros((1, n_balls)), np.cumsum(y, axis=0)])
    last_seen = np.full(n_balls, -1, dtype=int)
    chunks, targets, draw_indices = [], [], []
    for i in range(n_draws):
        if i >= min_history:
            windows = []
            for length in (10, 30, 100):
                size = min(length, i)
                windows.append((cumulative[i] - cumulative[i - size]) / size)
            gap = np.where(last_seen == -1, i, i - last_seen - 1)
            previous = y[i - 1]
            chunks.append(np.column_stack((
                np.arange(1, n_balls + 1),
                windows[0], windows[1], windows[2],
                cumulative[i] / i, gap, previous,
                np.full(n_balls, dates.iloc[i].weekday()),
            )).astype(np.float32))
            targets.append(y[i])
            draw_indices.append(i)
        last_seen[y[i] == 1] = i
    if not chunks:
        raise ValueError("Not enough drawings for feature construction")
    return np.vstack(chunks), np.concatenate(targets), np.asarray(draw_indices)

def normalize_probabilities(prob: np.ndarray, kind: str) -> np.ndarray:
    """Project candidate scores to their expected per-draw total (5 or 1)."""
    mass = 5 if kind == "white" else 1
    totals = prob.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("Nonpositive predicted probability total")
    out = prob * (mass / totals)
    if np.any(out > 1):
        # Capped renormalization, needed only for extreme pathological models.
        for _ in range(12):
            high = out >= 1
            out = np.minimum(out, 1)
            leftover = mass - out.sum(axis=1, keepdims=True)
            eligible = np.where(high, 0., out)
            denominator = eligible.sum(axis=1, keepdims=True)
            out += np.where(denominator > 0, leftover * eligible / np.maximum(denominator, 1e-12), 0.)
    return out

def evaluate_probabilities(df: pd.DataFrame, probabilities: np.ndarray, kind: str) -> dict:
    y = ball_indicators(df, kind)
    if probabilities.shape != y.shape:
        raise ValueError(f"Prediction shape {probabilities.shape} != labels {y.shape}")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Invalid predicted probabilities")
    if kind == "white":
        top = np.argsort(-probabilities, axis=1)[:, :5]
        mean_matches = float(np.take_along_axis(y, top, axis=1).sum(axis=1).mean())
        return {"brier": float(np.mean((probabilities - y) ** 2)),
                "white_mean_matches": mean_matches}
    top = np.argmax(probabilities, axis=1)
    true = np.argmax(y, axis=1)
    return {"brier": float(np.mean((probabilities - y) ** 2)),
            "red_hit_rate": float(np.mean(top == true)),
            "red_log_loss": float(-np.mean(np.log(
                np.clip(probabilities[np.arange(len(y)), true], 1e-12, 1))))}

def _xgb(seed: int) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=120, max_depth=3, learning_rate=0.045,
        subsample=0.85, colsample_bytree=0.9,
        reg_lambda=10.0, min_child_weight=8,
        objective="binary:logistic", eval_metric="logloss",
        tree_method="hist", random_state=seed, n_jobs=2,
    )

def fit_and_test(df: pd.DataFrame, kind: str) -> tuple[np.ndarray, dict, pd.DataFrame]:
    """2025 validation; refit using 2015–2025, then evaluate 2026 once."""
    X, y, indices = make_features(df, kind)
    dates = pd.to_datetime(df.draw_date)
    years = dates.iloc[indices].dt.year.to_numpy()
    n_balls = 69 if kind == "white" else 26
    # These masks target entire drawings (not randomly shuffled candidates).
    train_draws = years <= 2024
    valid_draws = years == 2025
    final_train_draws = years <= 2025
    test_draws = years == 2026
    if not all(mask.any() for mask in (train_draws, valid_draws, test_draws)):
        raise ValueError("Insufficient train/validation/test calendar coverage")
    rows = lambda draws: np.repeat(draws, n_balls)
    model = _xgb(2026)
    model.fit(X[rows(train_draws)], y[rows(train_draws)])
    valid_raw = model.predict_proba(X[rows(valid_draws)])[:, 1].reshape(-1, n_balls)
    valid_prob = normalize_probabilities(valid_raw, kind)
    valid_df = df.iloc[indices[valid_draws]].reset_index(drop=True)
    validation_metrics = evaluate_probabilities(valid_df, valid_prob, kind)
    model = _xgb(2026)
    model.fit(X[rows(final_train_draws)], y[rows(final_train_draws)])
    test_raw = model.predict_proba(X[rows(test_draws)])[:, 1].reshape(-1, n_balls)
    test_prob = normalize_probabilities(test_raw, kind)
    top_features = pd.DataFrame({
        "feature": FEATURE_NAMES, "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)
    return test_prob, validation_metrics, top_features.reset_index(drop=True)

def model_comparison(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    years = pd.to_datetime(df.draw_date).dt.year.to_numpy()
    test_indices = np.where(years == 2026)[0]
    test = df.iloc[test_indices].reset_index(drop=True)
    if len(test) == 0:
        raise ValueError("No 2026 test draws")
    records = []
    importance_tables = []
    for kind, n, fair in (("white", 69, WHITE_P), ("red", 26, RED_P)):
        prob_fair = np.full((len(test), n), fair)
        prob_bayes = online_bayesian_probabilities(df, test_indices, kind)
        prob_xgb, validation, importance = fit_and_test(df, kind)
        importance.insert(0, "kind", kind)
        importance_tables.append(importance)
        for name, probs in (("Fair probability", prob_fair),
                            ("Bayesian", prob_bayes),
                            ("XGBoost", prob_xgb)):
            score = evaluate_probabilities(test, probs, kind)
            if name == "Fair probability":
                # A fair model has no meaningful ranking; report mathematical
                # EXPECTED hits, not an arbitrary favorite-number ticket.
                if kind == "white":
                    score["white_mean_matches"] = 25 / 69
                else:
                    score["red_hit_rate"] = 1 / 26
            records.append({
                "ball_type": kind, "model": name, **score,
                "2025_validation_brier_xgboost":
                    validation["brier"] if name == "XGBoost" else np.nan,
                "drawings_tested": len(test),
                "hit_metric_is_theoretical": name == "Fair probability",
            })
    return pd.DataFrame(records), pd.concat(importance_tables, ignore_index=True)
