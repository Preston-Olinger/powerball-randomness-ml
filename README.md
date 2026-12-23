# Powerball randomness research (2015–2026)

A reproducible statistical investigation into whether published Powerball outcomes contain **detectable or predictively useful deviations** from a fair lottery. It is an educational project, not a strategy to make money or a guarantee of future winning numbers.

## The two tracks

1. **2026 descriptive story:** distribution of white balls and red Powerballs, recurring numbers, and comparisons to fair-lottery expectations.
2. **Historical inferential and predictive study:** Monte Carlo tests, Bayesian posterior probability estimates and XGBoost trained on earlier drawings and evaluated chronologically on 2026 results.

**Scope:** Main Powerball drawings only, current 5/69 + 1/26 game format from **2015-10-07**, frozen at **2026-12-21**. No Double Play, no earlier incompatible drawing formats. Powerball added Monday drawings in August 2021; dates are checked accordingly.

## Reproduce locally in VS Code

```bash
python -m venv .venv
# Activate .venv in your shell, then:
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.pipeline --simulations 10000
```

The pipeline fetches the official published history, validates number ranges / draw dates / distinct white balls, produces datasets, calculates statistics, fits models and generates charts.

After one successful online run, rerun without downloading:

```bash
python -m src.pipeline --offline --simulations 10000
```

In VS Code, select the `.venv` interpreter and open the four notebooks in `notebooks/`. Their code imports reusable functions from `src/`.

## Data sources

- [New York State Gaming Commission: Powerball Winning Numbers (Beginning 2010)](https://data.ny.gov/Government-Finance/Lottery-Powerball-Winning-Numbers-Beginning-2010/d6yy-54nr), downloadable via its official Socrata CSV endpoint.
- [Texas Lottery: historical Powerball CSV](https://www.texaslottery.com/export/sites/lottery/Games/Powerball/Winning_Numbers/download.html) for independent verification.
- [Powerball media center](https://www.powerball.com/media-center) for the date the current game matrix began, and [Monday-draw announcement](https://www.powerball.com/powerballr-launch-new-monday-drawing-double-playr-add-feature).

The `data/raw/` CSV is a normalized, frozen, sourced snapshot; `data/processed/` contains the 2026 subset. Data are copied into the project only after validation.

## Experiments and outputs

| Experiment | Implementation | Saved outputs |
|---|---|---|
| 2026 EDA | Frequency tables for 69 white / 26 red balls | `reports/tables/2026_*_frequency.csv`, PNGs |
| Null simulation | 10,000 fair-lottery seasons with no duplicate white balls within a draw | `reports/tables/monte_carlo_2026.csv` |
| Bayesian inference | White-ball Beta-binomial marginals and red-ball symmetric Dirichlet posterior | `reports/tables/bayesian_*_through_2025.csv` |
| XGBoost versus baselines | Candidate-level binary classifiers with 10/30/100-draw histories | `reports/tables/model_scores_2026.csv`, Brier charts, feature importances |

**Chronology and evaluation:** training period 2015–2024; 2025 validation only (no tuning after observing 2026); refit a fixed XGBoost configuration on 2015–2025, then score 2026 predictions. At each 2026 drawing, lagged input features and Bayesian updates use prior drawings, never that drawing or later ones. Both white and red predictions are probability-normalized to sum to 5 and 1 respectively.

**Model metrics:** per-candidate Brier loss; average top-five white-ball matches; top-one red-ball hits; red-ball log loss. The fair model has theoretical expected white matches **25/69 per drawing** and red hits **1/26**. Those fair hit figures are mathematical expectations, not observed simulated picks.

**Interpretation safeguards:** The five published white balls are sorted, NOT actual mechanical extraction order. Candidate features represent inclusion, never sorted position. The Monte Carlo p-values are descriptive, not pre-registered confirmatory tests. Posterior 95% intervals are marginal intervals, not family-wise significance claims. The 2026 year is already visible to the researcher, so the 'holdout' is chronological but not blind. Small effects require many independent drawings and replicated out-of-sample validation.

## Project layout

```text
data/{raw,processed}          Published and validated draws
src/data.py                   Fetching, parsing, verification
src/statistics.py             EDA, fair null, Bayesian modeling
src/models.py                 Chronological XGBoost and evaluation
src/pipeline.py               Full pipeline and charts
notebooks/01_eda_2026.ipynb
notebooks/02_monte_carlo.ipynb
notebooks/03_bayesian.ipynb
notebooks/04_xgboost.ipynb
tests/test_project.py
reports/{tables,figures}      Generated outputs
.github/workflows/research.yml
```

The GitHub Actions workflow runs tests, downloads source data, trains the models and stores plots / scores as artifacts and commits them back to the branch. The pipeline fails rather than pretending an incomplete 2026 source is complete.

## Separate forward-looking XGBoost demonstration

The historical EDA / Monte Carlo / backtesting pipeline above is **kept separate** from the prospective ticket demonstration. The new pipeline refits the fixed XGBoost model on all completed published drawings and ranks every candidate for the next scheduled drawing:

```bash
python -m src.forecast
```

For a frozen archival replay use `python -m src.forecast --offline --allow-stale`. The output includes ranked white/red candidate CSVs, a presentation-ready ticket comparison graphic, and an exact training data snapshot in `forecast/`.

See **[Forward XGBoost pipeline instructions](forecast/README.md)** for the model assumptions, timestamps, refresh behavior, and interpretation.

## Additional research (not part of v1)

Compare older versus recent training periods; add change-point detection only if motivated by independent equipment/ball-set metadata. Avoid large neural networks and extensive model shopping on a tiny dataset.
