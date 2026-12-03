# Scenario recommender

After each case the debrief proposes the next one. The recommender matches the player's
skill to the scenario's difficulty, follows the themes the player enjoyed, and never puts
an already-solved mystery first.

## Skill ratings (`alibi/recsys/elo.py`)

Each game is an Elo match between a player and a scenario; the player "wins" by solving.

- Players start at 1000. Scenarios start from their author prior: 700 + 600 x
  `difficulty_prior` (0.3 -> 880, 0.55 -> 1030, 0.8 -> 1180).
- Solve probability: 1 / (1 + 10^((scenario - player) / 400)).
- Score: solved 1, culprit found without enough evidence 0.5, wrong suspect 0.
- Update: player += 32 x (score - probability); scenario -= 16 x (score - probability).
  Scenarios move half as fast, so one player's luck does not re-rate a case for everyone;
  over many games the scenario ratings learn the real difficulty from outcomes.

Ratings are stored in SQLite (`players.rating`, `scenario_ratings`) and updated by
`alibi.recsys.service.record_result` at the end of each game.

## Ranking (`alibi/recsys/recommender.py`)

1. Scenarios never played come first. Replaying a mystery whose culprit you know has no
   value; a first version with novelty as a weighted term (0.2) still let 7.6 % of the
   simulated picks be replays.
2. Within each group, score = 0.6 x skill + 0.4 x themes:
   - **skill** = 1 - |p - 0.6| / 0.6, where p is the solve probability: a case with a 60 %
     chance is a little hard, which is more fun than a certain or hopeless one;
   - **themes**: mean of the player's past ratings (1-5 stars mapped to -1..1) over the
     scenario's themes, rescaled to [0, 1]; 0.5 without rated games.

Each recommendation carries readable reasons ("Matches your level: about 55 % chance to
solve it.", "Themes you enjoyed: poison.", "You have not played it yet.").

## Evaluation by simulation (`eval/simulate_recsys.py`)

Three scenarios are too few to measure a recommender on real play, so it is evaluated on
simulated players (`alibi/evaluation/recsys_sim.py`):

- a library of 12 scenarios with a hidden true difficulty, two themes each, and an author
  prior equal to the true difficulty plus noise (standard deviation 0.15);
- 200 players with a hidden skill (mean 1000, standard deviation 150) and a taste in
  [-1, 1] for each of 8 themes;
- 8 sessions per player; a game is solved with the Elo probability of true skill against
  true difficulty; stars grow with the taste for the themes and with the challenge fit;
- the recommender learns ratings online, shared by all players, as in the real system;
  the baseline picks a random unplayed scenario. 10 seeds (new library and population).

| Mean over 10 seeds (std) | Recommender | Random |
|---|---|---|
| Challenge gap \|p - 0.6\| (lower is better) | **0.187** (0.021) | 0.227 (0.027) |
| Mean stars | **3.31** (0.06) | 3.17 (0.08) |
| Solve rate | 0.54 (0.05) | 0.49 (0.06) |
| Replays | 0 % | 0 % |
| Final rating error (/400) | 0.231 (0.008) | 0.232 (0.005) |

The recommender cuts the challenge gap by 18 % and raises the mean rating by 0.14 star,
with no replay. The player's rating converges equally under both policies: the Elo update
does not depend on which scenario was picked.

## Limits

- The simulation encodes the same assumptions as the recommender (enjoyment peaks near a
  60 % chance, themes matter); it shows that the recommender exploits them, not that real
  players behave this way. Real ratings from the debrief screen will tell.
- With three scenarios, the ranking mostly orders the unplayed ones; the skill match
  matters more as the library grows.
