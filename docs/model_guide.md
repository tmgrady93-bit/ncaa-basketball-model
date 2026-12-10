# How these predictions work

The model estimates which team is more likely to win, then gives a projected
winning margin. It is designed to help you compare matchups, not to guarantee a
winner.

## The short version

For every team, the model looks at recent game performance and asks:

1. How well has this team played recently?
2. How strong were its recent opponents?
3. Is the team playing at home, away, or at a neutral site?

Those inputs produce three results:

- **Win probability:** the estimated chance that the displayed team wins.
- **Projected margin:** the estimated number of points by which the displayed
  winner may finish ahead.
- **Projected total:** the estimated combined score for both teams.

### Example

Suppose a projection says:

> Ole Miss — 58.4% win chance — projected margin 5.3 points

Read this as:

- The model picks Ole Miss to win.
- Ole Miss would win in about 58 out of 100 similar matchups, according to the
  model.
- Ole Miss's expected winning margin is about 5 points, with substantial
  uncertainty.

It does **not** mean the game is 58.4% certain to finish by exactly 5.3 points.

## What information the model uses

### Recent net rating

Net rating measures how many more points a team scored than it allowed after
adjusting for possessions. It is a compact way to describe overall performance.

The model averages the team's previous 10 games. The current game is excluded,
so its result cannot leak into its own prediction.

### Strength of recent opponents

Beating strong opponents means more than beating weak opponents. The model adds
context by tracking the recent net rating of each team's opponents.

The final strength edge is:

> your recent team strength plus your recent opponent strength, compared with
> the other team's equivalent measure

If a team has a positive strength edge, the model views it as the stronger side
heading into the matchup.

### Home-court advantage

The model also learns the usual advantage of playing at home. For neutral-site
games, that home-court input is removed.

## How the numbers are produced

One statistical model estimates win probability. A second, separate model
estimates the expected point margin. A third model estimates total points from
each team's recent scoring and points allowed. All are trained on completed
SportsDataverse NCAA games without using the current game's result as an input.

The model is trained again as newer completed games become available. It does
not make a prediction by simply matching team names or copying betting odds.

The current-season `team_box` and `schedule` parquet files are refreshed daily
from the SportsDataverse
[`ncaa-mbb-hoops-data`](https://github.com/sportsdataverse/ncaa-mbb-hoops-data)
repository. The scheduled job retrains the win, margin, and total models before
regenerating the upcoming projection export.

## DraftKings benchmark

The dashboard places the model's prediction beside the current DraftKings
moneyline favorite, spread, and total when a market match is available.
Moneyline prices are converted to no-vig implied probabilities before the
model edge is shown. Missing markets are labeled rather than treated as zero.
DraftKings prices are captured once each morning and remain fixed for that
day. The app polls the separate scores endpoint for live and final scores, so
an in-progress score update cannot replace the morning market snapshot.
The 8 AM DraftKings-matched rows are also copied into the rolling prediction
history before games begin. Completed-game scorecards can fill any missing
fields for older retained rows, but they do not replace an archived pregame
line.
The featured-game slider covers up to five previous days (as retained history
accumulates), today, and the next 14 days, with a tick for each day. Completed
games from the previous days retain their pregame projections, DraftKings
benchmarks, and final scores. The Odds API only returns scores from the last
three days, so older final scores come from the stored scorecard history.

The scorecard at the top has three sections for the previous day's completed
games: H2H (who picked the actual winner), Spread (whichever spread was closer
to the final margin), and Total (whichever total was closer to the final
combined score). Each section shows the percent of games each side won; ties
award no point. Match cards for games the model won on the spread are shaded
light green. The DraftKings side uses the 8 AM Central lines from that game day, the same
snapshot the app showed before tipoff. Completed results
come from The Odds API so the scorecard can remain current even when the
SportsDataverse completed-game feed is delayed.

The compact **Analysis** button beside a matchup's time opens one shared
comparison and is shown only when direct overlap exists. Only teams that both
selected teams actually played during the
current season count; recursive opponent chains do not. The popup reports each
team's raw scoring margins and records against shared opponents, plus an
average margin differential. The clicked team's 0-100 score is derived from
that differential with a logistic scale centered at 50. It is an illustrative
comparison, not a calibrated win probability, and has no home/away adjustment.
The matchup sorter can rank by this common-opponent score's distance from 50,
so the strongest direct overlap edges appear first. The "Hide live games"
checkbox next to the sorter keeps only games that have not started yet.

**MAE** means mean absolute error. For game totals, it is the average number
of points by which the projection missed the final combined score. Lower is
better.

## How successful have the predictions been?

The results below come from testing five completed seasons, 2022 through 2026.
For each season, the model was trained only on earlier seasons and then tested
on the later season. This is called **walk-forward testing**.

### About 72% of winners were picked correctly

**Winner accuracy: 71.9% on average.**

If the model predicted 100 games, it picked the actual winner correctly in
about 72 of them on the historical tests.

This is useful, but it is not a guarantee for the next 100 games. Close games
and unexpected performances will still produce misses.

### The model correctly ranked winners from losers

**AUC: 0.753 on average.**

AUC is a ranking score between 0.5 and 1.0:

- **0.5** means the ranking is no better than a coin flip.
- **1.0** means the model always ranks the winner above the loser.
- **0.753** means the model usually gives stronger win probabilities to teams
  that actually win.

You do not need to use this number day to day; it is a quality check on the
model.

### The confidence percentages were reasonably calibrated

**Brier score: 0.184, compared with 0.222 for a simple home-team baseline.**

The Brier score measures the quality of probabilities, not just whether the
winner was guessed correctly. Lower is better.

For example, a game predicted at 70% deserves a better probability score when
the favorite wins than when a team is predicted at 50%. The model's lower score
than the baseline means its percentages carried more useful information than
simply relying on the historical home-win rate.

The model's **log loss**, another probability-quality score where lower is
better, was **0.541** versus **about 0.638** for the simple home-team baseline.

### The projected margin was typically off by about 10.7 points

Across the historical tests, the average absolute margin error was **10.7
points**.

If the model projects an 8-point win, the final margin might be close, but a
normal miss of around 10 points is still possible in either direction. This
also means the displayed winner can still lose, especially in close matchups.

## Confidence labels

The app groups predictions this way:

- **Close matchup:** 50% to 54.9%
- **Lean:** 55% to 64.9%
- **Clear favorite:** 65% to 74.9%
- **Strong favorite:** 75% or higher

A 55% favorite is only a modest lean. It is much less certain than a 90%
favorite.

## Important limitations

- The model uses team-level recent performance, not injuries, suspensions,
  travel, rest, weather, player availability, or breaking news.
- A team with a new roster may not be represented perfectly by older results.
- Games against teams outside the available NCAA data population cannot be
  projected reliably and may be omitted.
- Basketball is unpredictable. Upsets do happen.
- These outputs are estimates for exploration, not guarantees or betting
  advice.

## Bottom line

Use the win probability to compare relative confidence, and use the projected
margin as a rough sense of expected separation. Treat games near 50% as close,
and remember that the model's historical winner-picking accuracy is about 72%,
not 100%.
