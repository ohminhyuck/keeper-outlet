# The Keeper as an Outlet: What the Goalkeeper Adds, and What Using Him Costs

**Analytics Cup 2.0, Football. Minhyuck Oh (University of Minnesota)**
Video: https://youtu.be/iNzhiThyI_s · Scene explorer: https://ohminhyuck.github.io/keeper-outlet/ · Code: https://github.com/ohminhyuck/keeper-outlet

## Question

The keeper is often the one teammate the press cannot mark, yet pressing metrics usually describe only the opponents. Two connected questions:

1. **Does knowing how the keeper is connected to the ball carrier help explain whether the team escapes the press?**
2. **When the keeper is open, what does actually passing to him buy, and what does it cost?**

The unit is the team's structure, not the keeper's skill.

## Data and scenes

- SkillCorner open data: 20 A-League 2024/25 matches, broadcast tracking at 10 fps plus dynamic events.
- Scene: every field-player possession that starts in the defensive third, with all 22 players tracked: **4,900 scenes** (28 dropped).
- Inputs are measured at the possession start frame; velocities use only the previous 0.3 s, so nothing after the decision leaks in.

## The keeper lane, with moving opponents

A line empty in a still frame can be closed by a forward already running into it, so I ask **"can any opponent reach a point on the lane before the ball?"** Opponents keep their current velocity for a 0.3 s reaction, then run straight at 7 m/s with a 1 m reach. The pass is a 14 m/s ground ball, up to 40 m.

- **Lane margin:** the smallest gap between opponent arrival and ball arrival along the lane (≤ 0 = cut).
- **Keeper time on the ball:** first opponent arrival at the keeper minus ball arrival.

These speeds are assumptions; other values flip the verdict in about 1 in 6 scenes of a one-match audit, so models also use the continuous margin. I first reviewed scenes from one match in a playback tool; frozen-frame distance sometimes called a lane open while a forward was already running into it, which is why opponent movement is in the model. All model inputs are taken at the frame the carrier receives the ball, before any pass.

## Outcomes (fixed before modelling)

- **Escape (main):** the team has the ball outside its defensive third within 10 s, before any opponent possession or stoppage (47%).
- **Loss (secondary):** opponent possession, or a stoppage against the team, within 5 s (28%).

## Result 1: the keeper adds a small, consistent signal

Three nested logistic regressions, scored on unseen matches (leave-one-match-out); uncertainty from resampling whole matches:

- **M1 pressure:** opponent distance, closing speed, opponents within 5 m and 10 m, location, possession start type, score.
- **M2:** M1 plus open lanes to outfield teammates (same lane model).
- **M3:** M2 plus the keeper block (distance, depth, lane open, margin, time on ball, onward exits, nearest opponent to keeper).

**Table 1. Held-out log loss (lower is better) and AUC.** Δ = M3 − M2 with 95% match-bootstrap interval.

| Outcome | M1 | M2 | M3 | Δ log loss | M3 better in |
|---|---|---|---|---|---|
| Escape (main) | 0.604 / 0.733 | 0.603 / 0.733 | **0.599 / 0.739** | −0.0042 [−0.0078, −0.0002] | 14 of 20 matches |
| Loss | 0.516 / 0.745 | 0.515 / 0.747 | **0.513 / 0.748** | −0.0020 [−0.0042, +0.0008] | 14 of 20 |

- For the pre-specified main outcome, the keeper block improves held-out prediction; the interval excludes zero, just. The effect is small (AUC +0.006).
- **Outfield lanes added almost nothing on top of pressure** (M2 ≈ M1), so the keeper signal is not just "more options."
- Keeper position and keeper connection each recover part of the gain. Keeper distance correlates with carrier position (r = 0.53 depth, 0.70 width), so single coefficients are not read causally.
- Raw rates show where it matters: with the nearest opponent 5–10 m away, loss within 5 s falls from 32% (lane cut) to 16% (ball arrives over 1 s ahead of anyone).

## Result 2: using the open keeper trades progress for safety

Added after Result 1, with population, comparison and estimator fixed before running. Among 3,141 scenes where the keeper lane was open and the carrier passed, I compare the 373 passes to the keeper with the expected outcome of the same scenes had the ball gone elsewhere: doubly robust weighting (AIPW) on every pre-decision feature above. Weighting balances all features (max standardised difference 0.045, from 0.53 raw); CIs from a match bootstrap.

![Figure 1](figures/fig1_keeper_tradeoff.png)

**Figure 1. Passing to an open keeper vs the adjusted estimate for the same scenes going elsewhere.** Labels: difference in percentage points [95% CI].

- **Safety:** passing to the keeper cuts loss within 5 s from 21% to 9% (−13 points [−17, −9]). The cut is biggest under tight pressure (−18 points).
- **Cost:** escape within 10 s falls from 52% to 24% (−28 points [−33, −23]). Part of this is the time to go backwards, but it persists at 15 s (−17 points) and 20 s (−13 [−19, −8]).
- Both effects hold in every pressure band.

**Reading:** passing to the keeper more than halves the chance of losing the ball, but in these matches the team usually did not turn that into progress within 20 seconds. So the useful question for a coach is probably what happens after the keeper has the ball.

## Limitations

- 20 matches, one league; Result 1 is small and only the main outcome is significant.
- Observational: players choose the keeper when it feels safe, and body shape or the keeper's call are not in the data, so Result 2 can still be confounded.
- The lane model ignores pass height, drag, body orientation and keeper movement. Off-screen keepers are often extrapolated (53% detected at t0).
- Escape uses event third labels, not a continuous ball path.

## Use and reuse

- `src/dynamic_lane.py`: a standalone moving-opponent lane check for any passer and receiver.
- `outputs/scenes.csv`: one row per scene with every feature and outcome, ready for better models.

## Run it

```bash
pip install -r requirements.txt
./run_all.sh   # downloads the open data (~1.8 GB, not stored here), rebuilds every number and figure
```

Data: [SkillCorner Open Data](https://github.com/SkillCorner/opendata). Code: MIT licence.
