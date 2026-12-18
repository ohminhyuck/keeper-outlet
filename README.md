# The Keeper as an Outlet: What the Goalkeeper Adds, and What Using Him Costs

**Analytics Cup 2.0, Football. Minhyuck Oh (University of Minnesota)**
Video: https://youtu.be/ihFHA5PP8Xo · Scene explorer: https://ohminhyuck.github.io/keeper-outlet/ · Code: https://github.com/ohminhyuck/keeper-outlet

**In short:** passing to an open keeper came with fewer losses for a few seconds, not longer.

1. An empty lane is not always an open one; players' choices agreed with a moving-opponent lane model.
2. The 5 s gap comes mostly from the pass rarely failing and had mostly closed by 20 s; exits from the defensive third were slower, with no clear drop in reaching the attacking third.
3. The lane check and a match review tool are open source.

## Question

I like Roberto De Zerbi. In my view he is one of the coaches who understands modern football best, and one of the most on-trend right now. Since his time at Brighton, he has built up play through the goalkeeper. Like Pep Guardiola with Ederson, he has used goalkeepers who are good with their feet to carry on his football philosophy. Jason Steele and Bart Verbruggen at Brighton, Gerónimo Rulli at Marseille, and now Antonín Kinský at Tottenham have each been trusted with that role, with different strengths.

What I wanted to look at is what a team gains and what it loses at the same time when it builds up through the goalkeeper, how we can analyze this and bring it into future football, and what people in football might be missing. I wanted to check statistically whether build-up through the goalkeeper is really efficient: whether it helps the team move the ball forward, and whether the team can stay safe at the back.

There is no public tracking data for De Zerbi's teams, so I asked the same question with the 20 A-League matches given for this competition. The results describe these teams, not De Zerbi's.

## Data and scenes

SkillCorner A-League 2024/25: 20 matches, 10 fps tracking and events. Scenes: field-player possessions starting in the defensive third, all 22 players tracked: **4,900** (28 dropped). Features use the possession start and at most 0.5 s before it.

## The keeper lane, with moving opponents

A lane empty in a still frame can be closed by a running forward, so I ask **"can any opponent reach a point on the lane before the ball?"** Opponents keep their velocity for a 0.3 s reaction, then run at 7 m/s with a 1 m reach; the pass is a 14 m/s ground ball, up to 40 m. "Open" is a model verdict with assumed speeds; models also use the continuous **lane margin** and **keeper time on the ball**. Seen from the pressing side, it measures whether defenders' positions and runs cover the pass.

Players read lanes similarly: with over 2 m of static clearance and the keeper within 40 m (3,335 passes), the keeper was chosen for 12.4% of model-open lanes vs 2.1% of blocked ones (adjusted gap 7.5 points [3.9, 10.5]; exploratory: only nine blocked-lane passes went to the keeper).

## Outcomes

Both stop when the opponent wins the ball or play stops.

- **Escape (main):** ball outside the defensive third within 10 s (45%); a proxy for beating the press.
- **Loss:** opponent possession, or a stoppage against the team, within 5 s (26%); includes throw-ins.

## Result 1: keeper information adds a small predictive signal

Nested logistic regressions scored on unseen matches: M1 pressure and location; M2 adds open outfield lanes; M3 adds keeper features (distance, depth, lane, margin, time on ball, onward lanes).

**Table 1. Held-out log loss / AUC.** Δ = M3 − M2, 95% interval, 2,000 match draws.

| Outcome | M1 | M2 | M3 | Δ log loss | M3 better in |
|---|---|---|---|---|---|
| Escape | 0.600 / 0.733 | 0.600 / 0.734 | **0.595 / 0.741** | −0.0051 [−0.0089, −0.0006] | 16 of 20 matches |
| Loss | 0.497 / 0.755 | 0.497 / 0.756 | **0.495 / 0.757** | −0.0020 [−0.0043, +0.0009] | 15 of 20 |

Small, non-causal; outfield lanes added almost nothing.

## Result 2: fewer early losses after open keeper passes

Of 3,141 open-lane scenes ending in a pass, 373 went to the keeper. These were compared with similar scenes passed elsewhere (doubly robust AIPW, cross-fitted by match; max standardised difference 0.06; 10,000 match draws, fixed scores): an adjusted comparison, not a proven causal effect. The 20 s and rest-of-attack checks came after review.

![Figure 1](figures/fig1_keeper_tradeoff.png)

**Figure 1.** Keeper passes vs adjusted similar scenes; labels: difference [95% CI].

- **5 s:** loss 7% vs 20% (−13 [−17, −10]). About three quarters comes from failed first passes (371 of 373 keeper passes completed); among completed first passes, −6 [−11, −2].
- **Over time:** the gap narrowed significantly by 20 s (+11 [+4, +18]), to −2 [−8, +4].
- **Speed:** leaving the third within 10 s, 19% vs 50% (−31 [−35, −27]).
- **Rest of the attack** (one scene per attack): attacking third 22% vs 25%, −3 [−8, +2] (−5 [−10, +1]); shots 3.8% vs 6.4%, −2.6 [−4.8, −0.2] (−2.5 [−5.6, +0.6]).
- E-value for the 5 s gap: 5.3 (interval 3.7), for unmeasured confounding.

## Limitations

- 20 matches, one league, 13 teams; observational, no body shape or keeper's call.
- The lane model ignores pass height and keeper movement; keepers were directly detected in 53.5% of scenes.
- Thirds come from event labels; stoppages are timed at the previous possession's end; follow-up stops at a favourable stoppage.
- After keeper passes of 45 m or more (n = 41), the team kept the next possession 32% of the time.

## Use and reuse

- `src/dynamic_lane.py`, `src/lane_review.py`: lane check for any ground pass; 17 tests.
- `src/review_match.py`: lists one match's moments to re-watch, with game clock.

## Run it

```bash
pip install -r requirements.txt
./run_all.sh   # downloads data (~1.8 GB), rebuilds all
```

Data: [SkillCorner Open Data](https://github.com/SkillCorner/opendata). Code: MIT licence.
