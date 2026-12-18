# MLB Home-Field Advantage: Does Where and When a Game Is Played Predict Who Wins?

Logistic-regression analysis of **12,148 MLB regular-season games (2021–2025)** testing whether
**home/away status, day vs. night, and ballpark** improve game-outcome predictions beyond each
team's past performance. Models are trained on 2021–2024 and evaluated on the held-out 2025 season.

> My part of a 5-person team project for **DS5110 (Introduction to Data Management and Processing),
> Northeastern University, Fall 2026**: *Environmental Influences on MLB Team and Player Outcomes*.
> Team repository: [Nehabk8/mlb-environmental-performance-analysis](https://github.com/Nehabk8/mlb-environmental-performance-analysis)

**Tools:** R · tidyverse (dplyr, ggplot2) · baseballr (MLB Stats API) · pROC · logistic regression ·
likelihood-ratio and DeLong tests · cross-validation · Google Colab

---

## Key findings

| Question | Answer |
|---|---|
| Is there a home-field advantage? | **Yes.** Home teams won **53.1%** of games (95% CI 52.2–54.0%, binomial p = 5e-12), and above 50% in every season (52.1%–54.3%). |
| Does day vs. night matter? | **No.** Home teams won 53.5% of day games vs. 52.9% of night games (p = 0.58). It adds nothing to the model (likelihood-ratio p = 0.31). |
| Does the ballpark matter? | **Mostly no, once team quality is removed.** Raw home win rate ranges from 41% to 67% by park, but that mostly reflects which teams are good. Only **Coors Field** shows a clear park effect (see the deep dive below). |
| Do these factors improve predictions? | **A little.** On 2025, log loss improves from 0.6849 to 0.6811 and accuracy from 55.2% to 56.7%. Past team performance does most of the work. |

## Method

**Data.** All regular-season games from the MLB Stats API (`baseballr::mlb_schedule`), excluding
postponed and cancelled games. Ballparks renamed during the period (Minute Maid Park → Daikin Park,
Guaranteed Rate Field → Rate Field) are matched by MLB's `venue_id`.

**Features with no look-ahead.** For each team and game: win %, runs scored per game, and runs allowed
per game, computed only from games played *before* that date. The same stats are added for the opponent.

**The two-rows-per-game problem.** Each game appears as two rows (one per team), and exactly one row
is a win. Anything both teams share, like the venue or day/night, therefore has a 50% team win rate
by construction and cannot predict a win on its own. These variables only matter through the home
team, so the models use a symmetric indicator `home_sign` (+1 for the home row, −1 for the away row)
and interact it with each factor:

| Model | Added terms |
|---|---|
| Baseline | team and opponent prior win %, runs scored, runs allowed |
| + Home/Away | `home_sign` |
| + Day/Night | `home_sign + home_sign:night` |
| + Venue | `home_sign:venue` (a separate home edge for each ballpark) |
| + All three | `home_sign:venue + home_sign:night` |

**Evaluation.** 5-fold cross-validation on 2021–2024 (folds split by game, so a game's two rows never
land in different folds), then a held-out test on 2025. Metrics: ROC AUC, log loss, Brier score,
accuracy, calibration. Likelihood-ratio tests compare nested models; DeLong tests compare AUCs.

## Results

**Held-out 2025 season**

| Model | AUC | Log loss | Brier | Accuracy |
|---|---|---|---|---|
| Baseline (history only) | 0.572 | 0.6849 | 0.2459 | 55.2% |
| + Home/Away | 0.588 | 0.6815 | 0.2442 | 56.0% |
| + Day/Night | 0.588 | 0.6815 | 0.2442 | 56.3% |
| + Venue | 0.587 | 0.6811 | 0.2440 | 56.6% |
| + All three | 0.588 | 0.6811 | 0.2440 | 56.7% |

5-fold CV on 2021–2024 shows the same pattern (AUC 0.578 for the baseline vs. 0.582–0.583 for the others).

**Likelihood-ratio tests (training data):** home/away vs. baseline p = 1e-15 · day/night vs. home/away
p = 0.31 · venue vs. home/away p = 7e-15.

**How to read the AUC numbers.** The AUC here is computed over team-perspective rows. In an equivalent
game-level setup (predicting "did the home team win?"), home advantage is absorbed by the model's
intercept and does not change AUC. Log loss and Brier score are the more comparable measures of what
home/away adds.

![Improvement over baseline](output/figures/05_model_comparison_2025.png)

## Venue deep dive: is there a real ballpark effect?

A park's raw home win rate mixes the park with team quality, because good teams win everywhere. To
separate them, I compared each team's **home win % with its own away win %** in the same seasons
(30 parks).

| Ballpark | Home win % | Same team's away win % | Home edge |
|---|---|---|---|
| Coors Field | 46.7% | 29.0% | **+17.7 pts** (p = 1e-7) |
| Dodger Stadium | 67.3% | 58.3% | +9.1 pts |
| Fenway Park | 53.6% | 49.6% | +4.0 pts (p = 0.26) |
| Nationals Park | 40.6% | 40.2% | +0.3 pts |

- The average team wins **6.4 points more often at home** than on the road.
- **Dodger Stadium** tops the raw ranking only because the Dodgers are strong everywhere. **Nationals Park** is last because the Nationals were equally weak on the road.
- **Most park-to-park differences are noise.** Only about 22% of the spread between parks exceeds what chance would produce. A test that all parks share one common edge cannot be rejected (p = 0.11), and park edges in 2021–22 barely predict 2024–25 (r = 0.27, p = 0.17). That is why venue adds little out of sample.
- **Coors Field (altitude) is the one clear exception.** Parks with extreme scoring show a bigger home edge (r = 0.41), but the link disappears without Coors (r = −0.03, p = 0.89).
- **Fenway Park** is the 2nd-highest scoring park (9.85 runs per game, behind Coors at 11.28), but the Red Sox home edge is below average.

![Home edge by ballpark](output/figures/08_home_edge_vs_away_by_venue.png)

## Figures

| | |
|---|---|
| ![](output/figures/01_home_win_rate_by_season.png) | ![](output/figures/02_home_win_rate_day_night.png) |
| ![](output/figures/03_home_win_rate_by_venue.png) | ![](output/figures/04_runs_per_game_by_venue.png) |
| ![](output/figures/06_roc_curves_2025.png) | ![](output/figures/07_calibration_2025.png) |

## Limitations

- These are predictive associations, not causal effects. Venue is confounded with team quality and roster construction.
- Two parks first used in 2025 (Sutter Health Park, George M. Steinbrenner Field) have no training history and are grouped as "Other".
- Prior stats carry over across seasons, and team renames (Indians → Guardians, Oakland Athletics → Athletics) reset a team's history in the models.
- The two rows of a game are not independent, so the DeLong p-values are somewhat optimistic.

## How to run

**Google Colab (easiest):** open [`notebooks/mlb_home_field_advantage.ipynb`](notebooks/mlb_home_field_advantage.ipynb)
in Colab, choose *Runtime → Change runtime type → R*, and run the cells top to bottom.

**R / RStudio:**
```r
source("R/01_team_models.R")      # downloads data, EDA, models, figures 01-07
source("R/02_venue_deep_dive.R")  # home-vs-away park analysis, figure 08
```
Figures are saved to `output/figures/` and tables to `output/tables/`. The downloaded schedule is cached in `data/`.

## Repository structure

```
R/01_team_models.R            data prep, EDA, logistic models, evaluation
R/02_venue_deep_dive.R        ballpark effect with team quality removed
notebooks/                    Colab version of both scripts
output/figures/               8 figures
output/tables/                model results and test statistics (CSV)
```

## Team and credits

DS5110 team: **Kate Bevec, Janvi Kishor Gabani, Neha Belavatha Krishnegowda, Karan Ritesh Patel, Amy Ziccarello.**

- **Player performance** (Kate, Neha, Karan): Statcast data pipeline, batter wOBA / ball-carry / strikeout models, and pitcher velocity models. See the team repository.
- **Team performance** (Amy, Janvi): Amy built the historical-performance baseline and the month/weather-region analysis. **This repository is my part:** the home/away, day/night, and venue analysis and models, plus the venue deep dive.
