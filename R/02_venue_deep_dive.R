# =============================================================================
# Venue deep dive: is there a real ballpark effect on home-field advantage?
# Compares each team's home win% with its OWN away win% in the same seasons,
# which removes team quality (a good team wins at home and on the road).
# Run R/01_team_models.R first (it downloads and caches the schedule).
# =============================================================================
library(tidyverse)

#uses the cached schedule from R/01_team_models.R
schedule_raw <- readRDS("data/schedule_raw_2021_2025.rds")

games <- schedule_raw %>% filter(game_type == "R", status_abstract_game_state == "Final") %>% transmute(
    game_pk, date = as.Date(official_date), season = as.integer(season),
    home_team = teams_home_team_name, away_team = teams_away_team_name,
    home_score = teams_home_score, away_score = teams_away_score,
    home_win = as.integer(teams_home_is_winner), venue_id, venue = venue_name) %>%
  filter(!is.na(home_score), !is.na(home_win)) %>% distinct(game_pk, .keep_all = TRUE)

#same team under two names
fix_team <- function(x) recode(x, "Cleveland Indians" = "Cleveland Guardians",
                               "Oakland Athletics" = "Athletics")
games <- games %>% mutate(home_team = fix_team(home_team), away_team = fix_team(away_team))
venue_names <- games %>% group_by(venue_id) %>% slice_max(date, n = 1, with_ties = FALSE) %>%
  select(venue_id, venue_label = venue)
games <- games %>% left_join(venue_names, by = "venue_id") %>% mutate(venue = venue_label)

#1. home edge per ballpark = tenant's home win% at the park - tenant's away win% same seasons
#   (removes team quality: a good team is good both at home and away)
tenant_seasons <- games %>% count(venue, home_team, season) %>% filter(n >= 40)

home_part <- games %>% semi_join(tenant_seasons, by = c("venue", "home_team", "season")) %>%
  group_by(venue, team = home_team) %>%
  summarise(home_g = n(), home_wp = mean(home_win), runs_pg = mean(home_score + away_score),
            seasons = n_distinct(season), .groups = "drop")

away_part <- games %>% select(-venue) %>%
  inner_join(tenant_seasons %>% select(venue, team = home_team, season),
             by = c("away_team" = "team", "season"), relationship = "many-to-many") %>%
  group_by(venue, team = away_team) %>%
  summarise(away_g = n(), away_wp = mean(1 - home_win), .groups = "drop")

park_edge <- home_part %>% inner_join(away_part, by = c("venue", "team")) %>%
  filter(home_g >= 150) %>%
  mutate(edge = home_wp - away_wp,
         se = sqrt(home_wp * (1 - home_wp) / home_g + away_wp * (1 - away_wp) / away_g),
         p_value = 2 * pnorm(-abs(edge / se))) %>%
  arrange(desc(edge))
print(park_edge %>% select(venue, team, seasons, home_wp, away_wp, edge, se, p_value), n = 40)

cat("\nLeague average home edge (home win% - away win%):",
    round(mean(park_edge$edge), 3), "\n")
cat("Raw home win rate spread:", round(range(park_edge$home_wp), 3), "\n")
cat("Edge spread after removing team quality:", round(range(park_edge$edge), 3), "\n")

#2a. is the spread in edges bigger than chance? compare real spread to expected noise
obs_var <- var(park_edge$edge)
noise_var <- mean(park_edge$se^2)
cat("\nObserved variance of edges:", signif(obs_var, 3),
    "\nVariance expected from chance alone:", signif(noise_var, 3),
    "\nShare of spread that is real (not noise):", round(max(0, 1 - noise_var / obs_var), 2), "\n")
#chi-square style test: are all parks consistent with one common edge?
w <- 1 / park_edge$se^2
common <- sum(w * park_edge$edge) / sum(w)
Q <- sum(w * (park_edge$edge - common)^2)
cat("Heterogeneity test: Q =", round(Q, 1), "df =", nrow(park_edge) - 1,
    "p =", signif(pchisq(Q, nrow(park_edge) - 1, lower.tail = FALSE), 3), "\n")

#2b. does a park's edge repeat? early (2021-2022) vs late (2024-2025)
edge_period <- function(yrs) {
  ts <- tenant_seasons %>% filter(season %in% yrs)
  h <- games %>% semi_join(ts, by = c("venue", "home_team", "season")) %>%
    group_by(venue, team = home_team) %>% summarise(h = mean(home_win), hn = n(), .groups = "drop")
  a <- games %>% select(-venue) %>% inner_join(ts %>% select(venue, team = home_team, season),
                            by = c("away_team" = "team", "season"), relationship = "many-to-many") %>%
    group_by(venue, team = away_team) %>% summarise(a = mean(1 - home_win), .groups = "drop")
  inner_join(h, a, by = c("venue", "team")) %>% filter(hn >= 120) %>% transmute(venue, edge = h - a)
}
early_late <- inner_join(edge_period(2021:2022), edge_period(2024:2025), by = "venue",
                         suffix = c("_early", "_late"))
ct <- cor.test(early_late$edge_early, early_late$edge_late)
cat("\nParks in both periods:", nrow(early_late),
    "\nCorrelation of park edge, 2021-22 vs 2024-25:", round(ct$estimate, 2),
    " p =", signif(ct$p.value, 3), "\n")

#3. is the edge bigger at unusual (extreme scoring) parks?
league_runs <- mean(games$home_score + games$away_score)
park_edge <- park_edge %>% mutate(runs_diff = runs_pg - league_runs)
c1 <- cor.test(park_edge$edge, abs(park_edge$runs_diff))
cat("\nCorrelation of home edge with how extreme the park's scoring is:",
    round(c1$estimate, 2), " p =", signif(c1$p.value, 3), "\n")
print(park_edge %>% filter(venue %in% c("Coors Field", "Fenway Park", "T-Mobile Park",
                                        "Dodger Stadium", "Nationals Park")) %>%
        select(venue, home_wp, away_wp, edge, p_value, runs_pg))

write_csv(park_edge, "output/tables/park_home_edge_vs_away.csv")

#summary statistics used in the README
c_no_coors <- with(filter(park_edge, venue != "Coors Field"), cor.test(edge, abs(runs_diff)))
deep_dive_summary <- tibble(
  statistic = c("parks", "league_avg_home_edge", "raw_home_wp_min", "raw_home_wp_max",
                "edge_min", "edge_max", "share_of_spread_real", "heterogeneity_Q",
                "heterogeneity_df", "heterogeneity_p", "early_late_parks", "early_late_cor",
                "early_late_p", "extreme_scoring_cor", "extreme_scoring_p",
                "extreme_scoring_cor_without_coors", "extreme_scoring_p_without_coors"),
  value = c(nrow(park_edge), mean(park_edge$edge), min(park_edge$home_wp), max(park_edge$home_wp),
            min(park_edge$edge), max(park_edge$edge), max(0, 1 - noise_var / obs_var), Q,
            nrow(park_edge) - 1, pchisq(Q, nrow(park_edge) - 1, lower.tail = FALSE),
            nrow(early_late), unname(ct$estimate), ct$p.value, unname(c1$estimate), c1$p.value,
            unname(c_no_coors$estimate), c_no_coors$p.value))
print(deep_dive_summary)
write_csv(deep_dive_summary, "output/tables/venue_deep_dive_summary.csv")

p_edge <- park_edge %>% mutate(venue = fct_reorder(venue, edge)) %>%
  ggplot(aes(x = edge, y = venue)) +
  geom_vline(xintercept = 0, linetype = "dashed") +
  geom_vline(xintercept = mean(park_edge$edge), color = "#2f6db5") +
  geom_errorbar(aes(xmin = edge - 1.96 * se, xmax = edge + 1.96 * se), width = 0,
                color = "grey60", orientation = "y") +
  geom_point(size = 2.2) +
  scale_x_continuous(labels = scales::percent) +
  labs(title = "Home Edge by Ballpark, Team Quality Removed",
       subtitle = "Team's home win% minus its away win%\nBars = 95% CI; blue line = league average",
       x = "Home win% minus away win%", y = NULL) +
  theme_minimal(base_size = 12)
ggsave("output/figures/08_home_edge_vs_away_by_venue.png", p_edge, width = 8, height = 9,
       dpi = 300, bg = "white")
p_edge
