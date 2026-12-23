"""Load and validate the public New York Lottery Powerball results feed."""
from __future__ import annotations
from pathlib import Path
import io
import requests
import numpy as np
import pandas as pd

DATA_URL = "https://data.ny.gov/resource/d6yy-54nr.csv"
START = pd.Timestamp("2015-10-07")
CUTOFF = pd.Timestamp("2026-12-21")
COLUMNS = ["draw_date", "white_ball_1", "white_ball_2", "white_ball_3",
           "white_ball_4", "white_ball_5", "powerball"]

def fetch_official_results(timeout: int = 90, *, cutoff: pd.Timestamp | None = CUTOFF) -> pd.DataFrame:
    """Download ALL rows, not the Socrata default of 1,000."""
    response = requests.get(
        DATA_URL, params={"$limit": 10000, "$order": "draw_date ASC"},
        headers={"User-Agent": "powerball-randomness-ml/1.0 (research project)"},
        timeout=timeout,
    )
    response.raise_for_status()
    return parse_official_csv(io.StringIO(response.text), cutoff=cutoff)

def parse_official_csv(source, *, cutoff: pd.Timestamp | None = CUTOFF) -> pd.DataFrame:
    raw = pd.read_csv(source)
    raw.columns = [str(col).strip().lower().replace(" ", "_") for col in raw.columns]
    required = {"draw_date", "winning_numbers"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Official data missing columns: {required - set(raw.columns)}")
    dates = pd.to_datetime(raw["draw_date"], errors="raise").dt.normalize()
    mask = dates >= START
    if cutoff is not None:
        mask &= dates <= cutoff
    raw, dates = raw.loc[mask], dates.loc[mask]
    rows = []
    for date, numbers in zip(dates, raw["winning_numbers"]):
        parts = str(numbers).replace("-", " ").split()
        if len(parts) != 6:
            raise ValueError(f"Unexpected winning numbers for {date.date()}: {numbers}")
        values = list(map(int, parts))
        rows.append([date, *sorted(values[:5]), values[5]])
    result = pd.DataFrame(rows, columns=COLUMNS)
    result = result.sort_values("draw_date").reset_index(drop=True)
    validate_draws(result, cutoff=cutoff)
    return result

def validate_draws(df: pd.DataFrame, *, require_complete_2026: bool = False,
                   cutoff: pd.Timestamp | None = CUTOFF) -> None:
    if list(df.columns) != COLUMNS:
        raise ValueError("Unexpected schema")
    if df.empty or df.draw_date.duplicated().any() or df.isna().any().any():
        raise ValueError("Missing, empty, or duplicate drawings")
    dates = pd.to_datetime(df.draw_date)
    if not dates.is_monotonic_increasing:
        raise ValueError("Drawings not in chronological order")
    if (dates < START).any() or (cutoff is not None and (dates > cutoff).any()):
        raise ValueError("Drawing outside current game matrix / analysis cutoff")
    white = df[COLUMNS[1:6]].to_numpy(dtype=int)
    red = df["powerball"].to_numpy(dtype=int)
    if (white < 1).any() or (white > 69).any() or (red < 1).any() or (red > 26).any():
        raise ValueError("Ball number outside valid range")
    if np.any(np.diff(white, axis=1) <= 0):
        raise ValueError("Five white balls must be distinct and sorted")
    for date in dates:
        allowed = (0, 2, 5) if date >= pd.Timestamp("2021-08-23") else (2, 5)
        if date.weekday() not in allowed:
            raise ValueError(f"Unexpected drawing weekday: {date}")
    if require_complete_2026:
        subset = dates[dates.dt.year == 2026]
        expected = pd.date_range("2026-01-01", CUTOFF, freq="D")
        expected = expected[expected.weekday.isin([0, 2, 5])]
        if list(subset) != list(expected):
            missing = sorted(set(expected) - set(subset))
            extra = sorted(set(subset) - set(expected))
            raise ValueError(f"2026 source incomplete or incorrect (missing={missing[:5]}, extra={extra[:5]})")

def save_datasets(df: pd.DataFrame, raw_path: Path, year_path: Path) -> None:
    for path in (raw_path, year_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    as_text = df.copy()
    as_text["draw_date"] = as_text.draw_date.dt.strftime("%Y-%m-%d")
    as_text.to_csv(raw_path, index=False)
    as_text.loc[as_text.draw_date.str.startswith("2026-")].to_csv(year_path, index=False)

def load_saved(path: Path, *, cutoff: pd.Timestamp | None = CUTOFF) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["draw_date"])
    df = df[COLUMNS].sort_values("draw_date").reset_index(drop=True)
    validate_draws(df, cutoff=cutoff)
    return df
