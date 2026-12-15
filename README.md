# The Keeper as an Outlet: What the Goalkeeper Adds, and What Using Him Costs

**Analytics Cup 2.0, Football. Minhyuck Oh (University of Minnesota)**
Video: https://youtu.be/nsbS6DXj6gA · Scene explorer: https://ohminhyuck.github.io/keeper-outlet/ · Code: https://github.com/ohminhyuck/keeper-outlet

## Question

I like Roberto De Zerbi. In my view he is one of the coaches who understands modern football best, and one of the most on-trend right now. Since his time at Brighton, he has built up play through the goalkeeper. Like Pep Guardiola with Ederson, he has used goalkeepers who are good with their feet to carry on his football philosophy. Jason Steele and Bart Verbruggen at Brighton, Gerónimo Rulli at Marseille, and now Antonín Kinský at Tottenham have each been trusted with that role, with different strengths.

What I wanted to look at is what a team gains and what it loses at the same time when it builds up through the goalkeeper, how we can analyze this and bring it into future football, and what people in football might be missing. I wanted to check statistically whether build-up through the goalkeeper is really efficient: whether it helps the team move the ball forward, and whether the team can stay safe at the back.

There is no public tracking data for De Zerbi's teams, so I asked the same question with the 20 A-League matches given for this competition. The results describe these teams, not De Zerbi's.

## Data and scenes

- SkillCorner A-League 2024/25: 20 matches, tracking at 10 fps plus dynamic events.
- Scenes: field-player possessions starting in the defensive third with all 22 players tracked: **4,900** (28 dropped).
- Inputs are taken at the reception frame; velocities use only the previous 0.3 s.

## The keeper lane, with moving opponents

A line empty in a still frame can be closed by a forward already running into it, so I ask **"can any opponent reach a point on the lane before the ball?"** Opponents keep their current velocity for a 0.3 s reaction, then run straight at 7 m/s with a 1 m reach. The pass is a 14 m/s ground ball, up to 40 m. "Open" is this model's verdict, not proof that the pass was really on.

- **Lane margin:** smallest gap between opponent and ball arrival along the lane (≤ 0 = cut).
- **Keeper time on the ball:** time from ball arrival to the first opponent reaching the keeper.

These speeds are assumptions; other values flip about 1 in 6 verdicts in one audited match, so models also use the continuous margin. A playback review of that match is why opponent movement is included.

## Outcomes (fixed before modelling)

- **Escape (main):** the team has the ball outside its defensive third within 10 s, before any opponent possession or stoppage (47%). A simple proxy for beating the press.
- **Loss (secondary):** opponent possession, or a stoppage awarded against the team within 5 s (28%); includes throw-ins, so not every loss is dangerous.

## Result 1: keeper information adds a small predictive signal

Three nested logistic regressions, scored on unseen matches (leave-one-match-out); uncertainty from resampling whole matches:

- **M1 pressure:** opponent distance, closing speed, opponents within 5/10 m, location, start type, score.
- **M2:** M1 plus open lanes to outfield teammates (same lane model).
- **M3:** M2 plus keeper features (distance, depth, lane open, margin, time on ball, onward exits, nearest opponent).

**Table 1. Held-out log loss (lower is better) and AUC.** Δ = M3 − M2 with 95% match-bootstrap interval.

| Outcome | M1 | M2 | M3 | Δ log loss | M3 better in |
|---|---|---|---|---|---|
| Escape (main) | 0.604 / 0.733 | 0.603 / 0.733 | **0.599 / 0.739** | −0.0042 [−0.0078, −0.0002] | 14 of 20 matches |
| Loss | 0.516 / 0.745 | 0.515 / 0.747 | **0.513 / 0.748** | −0.0020 [−0.0042, +0.0008] | 14 of 20 |

- Keeper features improve held-out prediction of escape, but the interval only just excludes zero after several comparisons: weak, non-causal evidence.
- Outfield lanes, measured this way, added almost nothing to pressure (M2 ≈ M1), so keeper information seems different, though a finer outfield measure could change this.

## Result 2: an open keeper is safer, but slower

Added after Result 1, with the setup fixed before running. Of 3,141 scenes with an open keeper lane ending in a pass, 373 went to the keeper. I compare them with similar scenes where the ball went elsewhere, using doubly robust weighting (AIPW) on all pre-decision features (max standardised difference 0.045 after weighting) and a match bootstrap: an adjusted comparison, not a proven causal effect.

![Figure 1](figures/fig1_keeper_tradeoff.png)

**Figure 1. Passing to an open keeper vs similar scenes going elsewhere (adjusted).** Labels: difference in percentage points [95% CI].

- **Safety:** loss within 5 s is 9% after keeper passes vs 21% estimated otherwise (−13 points [−17, −9]).
- **Escape:** within 10 s it is 24% vs 52% (−28 points [−33, −23]); at 20 s still −13 [−19, −8]. Slower build-ups beyond 20 s were not checked.
- Both differences appear in every pressure band.

**Reading:** passing to the keeper made the team safer, but in these matches it less often left the defensive third quickly. This does not mean less attacking power.

## Limitations

- 20 matches, one league, 13 teams; Result 1 is small.
- Observational: players pick the keeper when it feels safe, and body shape or the keeper's call are not in the data.
- The lane model ignores pass height, drag, body orientation and keeper movement. Off-screen keepers are often extrapolated (53% detected at t0).
- Escape uses event third labels, not a continuous ball path, and no attacking outcome (shots, chances) was measured.
- A keeper-built team may draw the press and then go long. Here, keeper passes over 45 m were won back only 32% of the time (n = 41), but teams with better long-passing keepers may differ.

## Use and reuse

- `src/dynamic_lane.py`: moving-opponent lane check for any passer and receiver.
- `outputs/scenes.csv`: every feature and outcome per scene.

## Run it

```bash
pip install -r requirements.txt
./run_all.sh   # downloads the data (~1.8 GB), rebuilds every number and figure
```

Data: [SkillCorner Open Data](https://github.com/SkillCorner/opendata). Code: MIT licence.
