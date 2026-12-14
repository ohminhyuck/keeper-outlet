# The Keeper as an Outlet: What the Goalkeeper Adds, and What Using Him Costs

**Analytics Cup 2.0, Football. Minhyuck Oh (University of Minnesota)**
Video: https://youtu.be/iNzhiThyI_s · Scene explorer: https://ohminhyuck.github.io/keeper-outlet/ · Code: https://github.com/ohminhyuck/keeper-outlet

## Question

I like Roberto De Zerbi. I think he understands modern football better than anyone, and he is the most on-trend coach right now. Since his time at Brighton, he has built up play through the goalkeeper. Like Pep Guardiola with Ederson, he has used goalkeepers who are good with their feet to carry on his football philosophy. Jason Steele and Bart Verbruggen at Brighton, Gerónimo Rulli at Marseille, and now Antonín Kinský at Tottenham have played, and are playing, the goalkeeper role De Zerbi wants.

What I wanted to look at is what a team gains and what it loses at the same time when it builds up through the goalkeeper, how we can analyze this and bring it into future football, and what people in football might be missing. I wanted to check statistically whether build-up through the goalkeeper is really efficient: whether it helps the team move the ball forward, and whether the team can stay safe at the back.

There is no public tracking data for De Zerbi's teams, so I used the 20 A-League matches given for this competition to test the same question.

## Data and scenes

- SkillCorner A-League 2024/25: 20 matches, tracking at 10 fps plus dynamic events.
- Scene: every field-player possession that starts in the defensive third, with all 22 players tracked: **4,900 scenes** (28 dropped).
- Inputs are taken at the reception frame; velocities use only the previous 0.3 s.

## The keeper lane, with moving opponents

A line empty in a still frame can be closed by a forward already running into it, so I ask **"can any opponent reach a point on the lane before the ball?"** Opponents keep their current velocity for a 0.3 s reaction, then run straight at 7 m/s with a 1 m reach. The pass is a 14 m/s ground ball, up to 40 m.

- **Lane margin:** smallest gap between opponent and ball arrival along the lane (≤ 0 = cut).
- **Keeper time on the ball:** first opponent arrival at the keeper minus ball arrival.

These speeds are assumptions; other values flip the verdict in about 1 in 6 scenes of a one-match audit, so models also use the continuous margin. Reviewing one match in a playback tool showed frozen-frame distance sometimes calling a lane open while a forward was already running into it, which is why opponent movement is in the model.

## Outcomes (fixed before modelling)

- **Escape (main):** the team has the ball outside its defensive third within 10 s, before any opponent possession or stoppage (47%).
- **Loss (secondary):** opponent possession, or a stoppage against the team, within 5 s (28%).

## Result 1: the keeper adds a small, consistent signal

Three nested logistic regressions, scored on unseen matches (leave-one-match-out); uncertainty from resampling whole matches:

- **M1 pressure:** opponent distance, closing speed, opponents within 5/10 m, location, start type, score.
- **M2:** M1 plus open lanes to outfield teammates (same lane model).
- **M3:** M2 plus keeper features (distance, depth, lane open, margin, time on ball, onward exits, nearest opponent).

**Table 1. Held-out log loss (lower is better) and AUC.** Δ = M3 − M2 with 95% match-bootstrap interval.

| Outcome | M1 | M2 | M3 | Δ log loss | M3 better in |
|---|---|---|---|---|---|
| Escape (main) | 0.604 / 0.733 | 0.603 / 0.733 | **0.599 / 0.739** | −0.0042 [−0.0078, −0.0002] | 14 of 20 matches |
| Loss | 0.516 / 0.745 | 0.515 / 0.747 | **0.513 / 0.748** | −0.0020 [−0.0042, +0.0008] | 14 of 20 |

- For the main outcome the keeper block improves held-out prediction; the interval just excludes zero. The effect is small (AUC +0.006).
- **Outfield lanes added almost nothing on top of pressure** (M2 ≈ M1), so the keeper signal is not just "more options."
- Keeper distance correlates with carrier position (r = 0.53–0.70), so single coefficients are not read causally.

## Result 2: using the open keeper trades progress for safety

Added after Result 1, with the setup fixed before running. Of 3,141 scenes with an open keeper lane ending in a pass, 373 went to the keeper. I compare them with the expected outcome of the same scenes had the ball gone elsewhere, using doubly robust weighting (AIPW) on all pre-decision features (max standardised difference 0.045 after weighting) and a match bootstrap.

![Figure 1](figures/fig1_keeper_tradeoff.png)

**Figure 1. Passing to an open keeper vs the adjusted estimate for the same scenes going elsewhere.** Labels: difference in percentage points [95% CI].

- **Safety:** passing to the keeper cuts loss within 5 s from 21% to 9% (−13 points [−17, −9]). The cut is biggest under tight pressure (−18 points).
- **Cost:** escape within 10 s falls from 52% to 24% (−28 points [−33, −23]), and still −13 [−19, −8] at 20 s, so it is not only the time to go backwards.
- Both effects hold in every pressure band.

**Reading:** passing to the keeper more than halves the chance of losing the ball, but in these matches the team usually did not turn that into progress within 20 seconds. So the useful question for a coach is probably what happens after the keeper has the ball.

## Limitations

- 20 matches, one league; Result 1 is small and only the main outcome is significant.
- Observational: players choose the keeper when it feels safe, and body shape or the keeper's call are not in the data, so Result 2 can still be confounded.
- The lane model ignores pass height, drag, body orientation and keeper movement. Off-screen keepers are often extrapolated (53% detected at t0).
- Escape uses event third labels, not a continuous ball path.

## Use and reuse

- `src/dynamic_lane.py`: moving-opponent lane check for any passer and receiver.
- `outputs/scenes.csv`: every feature and outcome per scene.

## Run it

```bash
pip install -r requirements.txt
./run_all.sh   # downloads the open data (~1.8 GB, not stored here), rebuilds every number and figure
```

Data: [SkillCorner Open Data](https://github.com/SkillCorner/opendata). Code: MIT licence.
