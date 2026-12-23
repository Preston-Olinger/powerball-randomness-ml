# Forward XGBoost demonstration pipeline

The **historical** `python -m src.pipeline` analysis remains unchanged and frozen through **December 21, 2026**. This separate `python -m src.forecast` command builds a forward-looking educational selection using all *completed* published draws available at runtime.

### Running in VS Code

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.forecast
```

To reproduce the original December 23, 2026 target forecast from the frozen local data:

```bash
python -m src.forecast --offline --allow-stale
```

The archival flag is intentional: it avoids presenting an old prediction as a current future drawing. For normal use, the pipeline fails if public results appear too stale to issue a forward prediction. Dates use the **America/New_York** calendar.

### How XGBoost selects numbers

1. Load and validate published Powerball draws under the current **5 white balls out of 69 + 1 red out of 26** game matrix.
2. Construct candidate-level XGBoost features from the **previous 10, 30, and 100 drawings**, overall past frequency, gap since last appearance, previous-draw appearance, candidate number, and target draw weekday.
3. Refit exactly the XGBoost configuration from the existing backtesting research, now using every published completed draw in the snapshot.
4. Generate estimates for every white-ball and red-ball candidate, normalized to total inclusion probability **5** for white and **1** for red. These scores are *not statistically calibrated* and should not be interpreted as empirically verified probabilities.
5. Produce one ticket from the **top five white scores and top red score**. As a visual foil, produce a separate **2026 frequency ticket**, using the same frozen 152 draws and lower-number tie-breaking.

### Reproducible outputs

- `forecast/data/training_snapshot.csv`: all results used for that specific forecast.
- `forecast/tables/xgboost_white_rankings.csv`: all 69 white candidates with estimated inclusion probabilities.
- `forecast/tables/xgboost_red_rankings.csv`: all 26 red candidates.
- `forecast/tables/demonstration_tickets.csv`: two distinct ticket selections and their selection logic.
- `forecast/figures/xgboost_top_white.png`, `xgboost_top_red.png`: top rankings relative to fair probability.
- `forecast/figures/ticket_comparison.png`: a presentation-ready side-by-side ticket graphic.
- `forecast/summary.json`: source provenance, model configuration note, sample size, and timestamp.

The [forward GitHub Actions workflow](../.github/workflows/forward-forecast.yml) runs tests, trains both models, and publishes outputs. It is separate from the historical research workflow and can be manually rerun once merged.

### Interpretation and limitations

This is a demonstration of **what a particular model would select**, not evidence of more favorable jackpot odds. Previous 2026 testing found no reproducible predictive advantage over fair randomness. Each valid combination remains equally likely under a fair drawing.

The target date is computed from the *latest published draw in the data source*, which may lag behind the real-world drawing schedule. The pipeline rejects stale dates by default. Generated files contain the exact input snapshot and target date so slides can show the information available at the time. Do not train on the outcome of the drawing being forecast.
