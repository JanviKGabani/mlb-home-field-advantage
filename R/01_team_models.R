# =============================================================================
# Team performance: Day/Night, Venue, and Home/Away
# Part of a DS5110 team project (Northeastern University, Fall 2026)
#
# Research question (team side): does adding home-field advantage, ballpark,
# and day/night context improve 2025 win predictions beyond historical
# team/opponent performance alone?
#
# Sections
#   0. Setup
#   1. Data (MLB schedule via baseballr, cached to data/)
#   2. Exploratory analysis + figures (home/away, day/night, venue)
#   3. Models: baseline vs. + home/away, + day/night, + venue, + all three
#   4. Evaluation: 5-fold CV on 2021-2024, held-out 2025 test set
#   5. Figures for the write-up / slides
#
# Outputs go to output/figures/ and output/tables/.
#
# IMPORTANT modeling note
# -----------------------
# The team-game data has TWO rows per game (one per team), and exactly one of
# them is a win. So any variable that is the same for both rows of a game
# (venue, day_night, month) cannot predict a win on its own: every venue and
# every day/night slot has a 50% team win rate by construction.
# These variables only carry information through the HOME team, e.g.
# "is the home edge bigger at night?" or "is the home edge bigger at Coors?".
# So we model them as interactions with a symmetric home indicator:
#     home_sign = +1 for the home team row, -1 for the away team row
# which gives the two rows of a game mirror-image adjustments.
# The EDA uses home-team win rate (one row per game) for the same reason.
# =============================================================================

# ---- 0. Setup ---------------------------------------------------------------
pkgs <- c("baseballr", "tidyverse", "lubridate", "pROC")
missing_pkgs <- pkgs[!pkgs %in% rownames(installed.packages())]
if (length(missing_pkgs) > 0) install.packages(missing_pkgs)

library(baseballr)
library(tidyverse)
library(lubridate)
library(pROC)

set.seed(5110)
dir.create("data", showWarnings = FALSE)
dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)
dir.create("output/tables", recursive = TRUE, showWarnings = FALSE)

save_plot <- function(p, name, w = 8, h = 5) {
  ggsave(file.path("output/figures", paste0(name, ".png")), p,
         width = w, height = h, dpi = 300, bg = "white")
  print(p)  # also show the plot (Colab / RStudio)
}
theme_set(theme_minimal(base_size = 12))

# ---- 1. Data ----------------------------------------------------------------
# Same cleaning steps as the team's shared pipeline. The raw schedule is
# cached so the API is only hit once.
raw_path <- "data/schedule_raw_2021_2025.rds"
if (file.exists(raw_path)) {
  schedule_raw <- readRDS(raw_path)
} else {
  schedule_raw <- map(2021:2025, ~ mlb_schedule(season = .x)) %>% bind_rows()
  saveRDS(schedule_raw, raw_path)
}

games <- schedule_raw %>%
  filter(game_type == "R", status_abstract_game_state == "Final") %>%
  transmute(game_pk, date = as.Date(official_date), season = as.integer(season),
            month = lubridate::month(as.Date(official_date)),
            home_team = teams_home_team_name, away_team = teams_away_team_name,
            home_score = teams_home_score, away_score = teams_away_score,
            home_win = as.integer(teams_home_is_winner),
            away_win = as.integer(teams_away_is_winner),
            venue_id, venue = venue_name, day_night, series_game_number) %>%
  filter(!is.na(home_score), !is.na(away_score),
         !is.na(home_win), !is.na(away_win)) %>%
  distinct(game_pk, .keep_all = TRUE)

# Some parks were renamed during 2021-2025 (Minute Maid Park -> Daikin Park,
# Guaranteed Rate Field -> Rate Field). Group by MLB's stable venue_id and
# label each park with its most recent name, so a renamed park is not
# treated as a brand-new ballpark in the 2025 test set.
venue_labels <- games %>% group_by(venue_id) %>%
  slice_max(date, n = 1, with_ties = FALSE) %>%
  select(venue_id, venue_label = venue)
games <- games %>% left_join(venue_labels, by = "venue_id") %>%
  mutate(venue = venue_label) %>% select(-venue_label)

home_games <- games %>% transmute(game_pk, date, season, month,
  team = home_team, opponent = away_team, is_home = 1,
  runs_scored = home_score, runs_allowed = away_score, win = home_win,
  venue, day_night, series_game_number)

away_games <- games %>% transmute(game_pk, date, season, month,
  team = away_team, opponent = home_team, is_home = 0,
  runs_scored = away_score, runs_allowed = home_score, win = away_win,
  venue, day_night, series_game_number)

team_games <- bind_rows(home_games, away_games) %>%
  arrange(date, game_pk, team) %>%
  group_by(team) %>% arrange(date, game_pk, .by_group = TRUE) %>%
  mutate(games_played_prior = row_number() - 1,
         team_win_pct_prior = lag(cummean(win)),
         team_runs_avg_prior = lag(cummean(runs_scored)),
         team_runs_allowed_avg_prior = lag(cummean(runs_allowed))) %>%
  ungroup()

opponent_stats <- team_games %>%
  select(game_pk, team, opp_win_pct_prior = team_win_pct_prior,
         opp_runs_avg_prior = team_runs_avg_prior,
         opp_runs_allowed_avg_prior = team_runs_allowed_avg_prior)

team_games <- team_games %>%
  left_join(opponent_stats, by = c("game_pk", "opponent" = "team"),
            relationship = "many-to-one")

# Quick data checks
cat("\nGames per season:\n"); print(games %>% count(season))
cat("\nDay/night values:\n"); print(games %>% count(day_night))
cat("\nTeam-game rows per game (should all be 2):\n")
print(team_games %>% count(game_pk) %>% count(n))

# ---- 2. Exploratory analysis ------------------------------------------------
# Helper: win rate with a 95% Wald confidence interval
rate_ci <- function(df, ...) {
  df %>% group_by(...) %>%
    summarise(games = n(), home_wins = sum(home_win),
              home_win_rate = mean(home_win), .groups = "drop") %>%
    mutate(se = sqrt(home_win_rate * (1 - home_win_rate) / games),
           lo = home_win_rate - 1.96 * se, hi = home_win_rate + 1.96 * se)
}

# 2a. Home/Away ---------------------------------------------------------------
home_overall <- rate_ci(games)
home_by_season <- rate_ci(games, season)
cat("\nOverall home win rate:\n"); print(home_overall)
cat("\nHome win rate by season:\n"); print(home_by_season)
# One-sample test: is the home win rate different from 50%?
home_test <- binom.test(sum(games$home_win), nrow(games), p = 0.5)
print(home_test)

runs_home_away <- team_games %>%
  group_by(is_home = if_else(is_home == 1, "Home", "Away")) %>%
  summarise(win_rate = mean(win), runs_per_game = mean(runs_scored),
            runs_allowed_per_game = mean(runs_allowed), .groups = "drop")
print(runs_home_away)

p_home_season <- ggplot(home_by_season,
                        aes(x = factor(season), y = home_win_rate)) +
  geom_col(fill = "#2f6db5", width = 0.65) +
  geom_errorbar(aes(ymin = lo, ymax = hi), width = 0.2) +
  geom_hline(yintercept = 0.5, linetype = "dashed") +
  geom_text(aes(label = scales::percent(home_win_rate, 0.1), y = hi + 0.01),
            size = 3.5) +
  coord_cartesian(ylim = c(0.45, 0.58)) +
  scale_y_continuous(labels = scales::percent) +
  labs(title = "Home Team Win Rate by Season, 2021-2025",
       subtitle = "Error bars = 95% CI; dashed line = no home advantage",
       x = "Season", y = "Home Team Win Rate")
save_plot(p_home_season, "01_home_win_rate_by_season")

# 2b. Day/Night ---------------------------------------------------------------
dn_games <- games %>% filter(!is.na(day_night))
dn_overall <- rate_ci(dn_games, day_night)
dn_by_season <- rate_ci(dn_games, season, day_night)
cat("\nHome win rate by day/night:\n"); print(dn_overall)
# Is the home win rate different for day vs night games?
dn_test <- prop.test(dn_overall$home_wins, dn_overall$games)
print(dn_test)

dn_runs <- dn_games %>% group_by(day_night) %>%
  summarise(games = n(), share = n() / nrow(dn_games),
            total_runs_per_game = mean(home_score + away_score),
            home_runs = mean(home_score), away_runs = mean(away_score),
            .groups = "drop")
print(dn_runs)

p_dn <- ggplot(dn_by_season,
               aes(x = factor(season), y = home_win_rate, fill = day_night)) +
  geom_col(position = position_dodge(0.75), width = 0.7) +
  geom_errorbar(aes(ymin = lo, ymax = hi),
                position = position_dodge(0.75), width = 0.2) +
  geom_hline(yintercept = 0.5, linetype = "dashed") +
  coord_cartesian(ylim = c(0.42, 0.62)) +
  scale_fill_manual(values = c(day = "#f2b134", night = "#1f3a68"),
                    labels = c(day = "Day", night = "Night")) +
  scale_y_continuous(labels = scales::percent) +
  labs(title = "Home Team Win Rate: Day vs. Night Games",
       subtitle = "Error bars = 95% CI",
       x = "Season", y = "Home Team Win Rate", fill = NULL)
save_plot(p_dn, "02_home_win_rate_day_night")

# 2c. Venue -------------------------------------------------------------------
venue_rates <- rate_ci(games, venue) %>%
  left_join(games %>% group_by(venue) %>%
              summarise(runs_per_game = mean(home_score + away_score)),
            by = "venue") %>%
  arrange(desc(home_win_rate))
write_csv(venue_rates, "output/tables/venue_home_win_rates.csv")

# Venues with few games are neutral-site / special events / temporary parks
cat("\nVenues with < 100 games (neutral sites, temporary parks):\n")
print(venue_rates %>% filter(games < 100) %>% select(venue, games))

# Chi-square test: does home win rate differ across regular venues?
venue_main <- games %>% group_by(venue) %>% filter(n() >= 100) %>% ungroup()
venue_test <- chisq.test(table(venue_main$venue, venue_main$home_win))
print(venue_test)

p_venue <- venue_rates %>% filter(games >= 100) %>%
  mutate(venue = fct_reorder(venue, home_win_rate)) %>%
  ggplot(aes(x = home_win_rate, y = venue)) +
  geom_vline(xintercept = home_overall$home_win_rate, color = "#2f6db5") +
  geom_vline(xintercept = 0.5, linetype = "dashed") +
  geom_errorbar(aes(xmin = lo, xmax = hi), width = 0, color = "grey60",
                orientation = "y") +
  geom_point(size = 2.2) +
  scale_x_continuous(labels = scales::percent) +
  labs(title = "Home Team Win Rate by Ballpark, 2021-2025",
       subtitle = "Ballparks with 100+ games; bars = 95% CI; blue = league average",
       x = "Home Team Win Rate", y = NULL)
save_plot(p_venue, "03_home_win_rate_by_venue", w = 8, h = 9)

# Park scoring environment (useful context for the player group too)
p_venue_runs <- venue_rates %>% filter(games >= 100) %>%
  mutate(venue = fct_reorder(venue, runs_per_game)) %>%
  ggplot(aes(x = runs_per_game, y = venue)) +
  geom_col(fill = "#8a5a9e") +
  geom_vline(xintercept = mean(games$home_score + games$away_score),
             linetype = "dashed") +
  labs(title = "Total Runs per Game by Ballpark, 2021-2025",
       subtitle = "Dashed line = league average",
       x = "Runs per Game (both teams)", y = NULL)
save_plot(p_venue_runs, "04_runs_per_game_by_venue", w = 8, h = 9)

# ---- 3. Models --------------------------------------------------------------
# Lump venues with fewer than 100 TRAINING games (neutral sites, temporary
# parks) into "Other". Venues first used in 2025 (Sutter Health Park for the
# Athletics, George M. Steinbrenner Field for the Rays) also become "Other",
# since the model has no history for them.
train_venue_counts <- games %>% filter(season <= 2024) %>% count(venue)
keep_venues <- train_venue_counts %>% filter(n >= 100) %>% pull(venue)

model_data <- team_games %>%
  drop_na(team_win_pct_prior, opp_win_pct_prior, team_runs_avg_prior,
          team_runs_allowed_avg_prior, opp_runs_avg_prior,
          opp_runs_allowed_avg_prior, day_night) %>%
  mutate(home_sign = if_else(is_home == 1, 1, -1),
         night = as.integer(day_night == "night"),
         venue_grp = factor(if_else(venue %in% keep_venues, venue, "Other")))

train_data <- model_data %>% filter(season <= 2024)
test_data  <- model_data %>% filter(season == 2025)
cat("\nTrain rows:", nrow(train_data), " Test rows:", nrow(test_data), "\n")
cat("2025 test rows mapped to venue 'Other':",
    sum(test_data$venue_grp == "Other"), "\n")

baseline_terms <- "team_win_pct_prior + opp_win_pct_prior +
  team_runs_avg_prior + team_runs_allowed_avg_prior +
  opp_runs_avg_prior + opp_runs_allowed_avg_prior"

formulas <- list(
  "Baseline (history only)" = paste("win ~", baseline_terms),
  # Home/Away: a single league-wide home edge
  "+ Home/Away" = paste("win ~", baseline_terms, "+ home_sign"),
  # Day/Night: home edge allowed to differ for night games
  "+ Day/Night" = paste("win ~", baseline_terms, "+ home_sign + home_sign:night"),
  # Venue: a separate home edge for every ballpark
  "+ Venue" = paste("win ~", baseline_terms, "+ home_sign:venue_grp"),
  # All three environmental factors together
  "+ All three" = paste("win ~", baseline_terms,
                        "+ home_sign:venue_grp + home_sign:night")
) %>% map(as.formula)

fits <- map(formulas, ~ glm(.x, data = train_data, family = binomial))

# Coefficients for the readable models
for (nm in c("+ Home/Away", "+ Day/Night")) {
  cat("\n====", nm, "====\n"); print(summary(fits[[nm]])$coefficients)
}
# Venue-specific home edge (log-odds per unit of home_sign; x2 = home vs away)
venue_coefs <- summary(fits[["+ Venue"]])$coefficients %>%
  as.data.frame() %>% rownames_to_column("term") %>%
  filter(str_detect(term, "home_sign:venue_grp")) %>%
  transmute(venue = str_remove(term, "home_sign:venue_grp"),
            home_edge_logodds = Estimate, se = `Std. Error`,
            p_value = `Pr(>|z|)`) %>%
  arrange(desc(home_edge_logodds))
write_csv(venue_coefs, "output/tables/venue_home_edge_coefficients.csv")

# Likelihood-ratio tests on the training data (nested models)
lrt <- bind_rows(
  tibble(comparison = "Home/Away vs Baseline",
         p_value = anova(fits[[1]], fits[[2]], test = "LRT")$`Pr(>Chi)`[2]),
  tibble(comparison = "Day/Night vs Home/Away",
         p_value = anova(fits[[2]], fits[[3]], test = "LRT")$`Pr(>Chi)`[2]),
  tibble(comparison = "Venue vs Home/Away",
         p_value = anova(fits[[2]], fits[[4]], test = "LRT")$`Pr(>Chi)`[2]),
  tibble(comparison = "All three vs Venue",
         p_value = anova(fits[[4]], fits[[5]], test = "LRT")$`Pr(>Chi)`[2])
)
cat("\nLikelihood-ratio tests (training data):\n"); print(lrt)
write_csv(lrt, "output/tables/likelihood_ratio_tests.csv")

# ---- 4. Evaluation ----------------------------------------------------------
log_loss <- function(y, p) {
  p <- pmin(pmax(p, 1e-15), 1 - 1e-15)
  -mean(y * log(p) + (1 - y) * log(1 - p))
}
metrics <- function(y, p, threshold = 0.5) {
  pred <- as.integer(p >= threshold)
  tp <- sum(pred == 1 & y == 1); fp <- sum(pred == 1 & y == 0)
  fn <- sum(pred == 0 & y == 1)
  tibble(auc = as.numeric(auc(roc(y, p, quiet = TRUE))),
         log_loss = log_loss(y, p),
         brier = mean((p - y)^2),
         accuracy = mean(pred == y),
         precision = tp / (tp + fp),
         recall = tp / (tp + fn))
}

# 4a. 5-fold CV on 2021-2024. Folds are assigned by GAME so both rows of a
#     game stay in the same fold (otherwise the mirror row leaks the answer).
game_folds <- train_data %>% distinct(game_pk) %>%
  mutate(fold = sample(rep(1:5, length.out = n())))
train_cv <- train_data %>% left_join(game_folds, by = "game_pk")

cv_results <- imap_dfr(formulas, function(f, nm) {
  map_dfr(1:5, function(k) {
    tr <- filter(train_cv, fold != k); va <- filter(train_cv, fold == k)
    m <- glm(f, data = tr, family = binomial)
    metrics(va$win, predict(m, va, type = "response")) %>% mutate(fold = k)
  }) %>% summarise(across(-fold, mean)) %>% mutate(model = nm, .before = 1)
})
cat("\n5-fold CV (2021-2024), mean across folds:\n")
print(cv_results, width = Inf)
write_csv(cv_results, "output/tables/cv_results_2021_2024.csv")

# 4b. Held-out 2025 season
test_preds <- imap_dfc(fits, ~ tibble(!!.y := predict(.x, test_data,
                                                       type = "response")))
test_results <- imap_dfr(test_preds, ~ metrics(test_data$win, .x) %>%
                           mutate(model = .y, .before = 1))
cat("\nHeld-out 2025 test results:\n"); print(test_results, width = Inf)
write_csv(test_results, "output/tables/test_results_2025.csv")

# DeLong test: AUC of each expanded model vs baseline on the same 2025 rows.
# (Caveat: the two rows of a game are not independent, so p-values are
#  somewhat optimistic.)
roc_base <- roc(test_data$win, test_preds[[1]], quiet = TRUE)
delong <- map_dfr(names(test_preds)[-1], function(nm) {
  r <- roc(test_data$win, test_preds[[nm]], quiet = TRUE)
  t <- roc.test(roc_base, r, method = "delong", paired = TRUE)
  tibble(model = nm, auc_baseline = as.numeric(auc(roc_base)),
         auc_model = as.numeric(auc(r)), p_value = t$p.value)
})
cat("\nDeLong tests vs baseline (2025):\n"); print(delong)
write_csv(delong, "output/tables/delong_vs_baseline_2025.csv")

# ---- 5. Figures for the write-up -------------------------------------------
# 5a. Model comparison on 2025
# Plot the IMPROVEMENT over baseline so small differences are visible
base_row <- test_results %>% filter(model == "Baseline (history only)")
p_compare <- test_results %>%
  filter(model != "Baseline (history only)") %>%
  transmute(model,
            `AUC gain vs. baseline` = auc - base_row$auc,
            `Log-loss reduction vs. baseline` = base_row$log_loss - log_loss) %>%
  pivot_longer(-model) %>%
  mutate(model = factor(model, levels = rev(names(formulas)))) %>%
  ggplot(aes(x = value, y = model)) +
  geom_col(fill = "#2f6db5", width = 0.6) +
  geom_vline(xintercept = 0) +
  geom_text(aes(label = sprintf("+%.4f", value)), hjust = -0.15, size = 3.3) +
  facet_wrap(~ name, scales = "free_x") +
  scale_x_continuous(expand = expansion(mult = c(0, 0.3))) +
  labs(title = "Held-out 2025: Improvement over History-only Baseline",
       subtitle = sprintf("Baseline AUC = %.3f, log loss = %.4f; bars to the right = better",
                         base_row$auc, base_row$log_loss),
       x = NULL, y = NULL) +
  theme(panel.spacing = unit(2.5, "lines"))
save_plot(p_compare, "05_model_comparison_2025", w = 9, h = 5)

# 5b. ROC curves on 2025
roc_df <- imap_dfr(test_preds, function(p, nm) {
  r <- roc(test_data$win, p, quiet = TRUE)
  tibble(model = nm, fpr = 1 - r$specificities, tpr = r$sensitivities)
}) %>% mutate(model = factor(model, levels = names(formulas)))
p_roc <- ggplot(roc_df %>% filter(model %in% c("Baseline (history only)",
                                              "+ Home/Away", "+ All three")),
                aes(fpr, tpr, color = model)) +
  geom_line(linewidth = 0.8) +
  geom_abline(linetype = "dashed", color = "grey50") +
  scale_color_manual(values = c("grey50", "#2f6db5", "#d1495b")) +
  labs(title = "ROC Curves on 2025 Held-out Season",
       x = "False positive rate", y = "True positive rate", color = NULL) +
  theme(legend.position = "bottom")
save_plot(p_roc, "06_roc_curves_2025", w = 6.5, h = 6)

# 5c. Calibration on 2025 (deciles of predicted probability)
calib <- imap_dfr(test_preds[c("Baseline (history only)", "+ All three")],
  ~ tibble(model = .y, p = .x, y = test_data$win)) %>%
  group_by(model) %>% mutate(bin = ntile(p, 10)) %>%
  group_by(model, bin) %>%
  summarise(pred = mean(p), obs = mean(y), n = n(), .groups = "drop")
p_calib <- ggplot(calib, aes(pred, obs, color = model)) +
  geom_abline(linetype = "dashed", color = "grey50") +
  geom_line() + geom_point(size = 2) +
  scale_x_continuous(labels = scales::percent) +
  scale_y_continuous(labels = scales::percent) +
  scale_color_manual(values = c("Baseline (history only)" = "grey50",
                                "+ All three" = "#d1495b"),
                     breaks = c("Baseline (history only)", "+ All three")) +
  labs(title = "Calibration on 2025: Predicted vs. Actual Win Rate",
       subtitle = "Each point = one decile of predicted probability",
       x = "Mean predicted win probability", y = "Actual win rate",
       color = NULL) +
  theme(legend.position = "bottom")
save_plot(p_calib, "07_calibration_2025", w = 6.5, h = 6)

cat("\nDone. Figures in output/figures/, tables in output/tables/\n")
