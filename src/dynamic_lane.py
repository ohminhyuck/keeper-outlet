"""Is a pass lane open once opponents' current movement is taken into account?

Instead of asking whether the straight line is empty right now, ask whether any opponent
can reach a point on the lane before the ball does.
- Opponent velocity: backward difference over the last 0.3 s (no future frames).
- Opponent model: keeps its current velocity during a reaction time, then runs straight
  at top speed; it can touch the ball within REACH metres.
- Ball model: constant-speed ground pass from carrier to target. No height, drag or
  wind-up time.
Two separate quantities:
  1) lane margin: min over lane points and opponents of (opponent arrival - ball arrival).
     <= 0 means the lane is cut.
  2) time on the ball for the receiver: (fastest opponent arrival at the receiver) - (ball arrival).
Ball speed, reaction time and top speed are scenarios, not ground truth; SCENARIOS lets
you check sensitivity.
"""
import math

SCENARIOS = {
    'main':       dict(ball=14.0, react=0.3, vmax=7.0),
    'slow_ball':  dict(ball=10.0, react=0.3, vmax=7.0),
    'fast_ball':  dict(ball=18.0, react=0.3, vmax=7.0),
    'slow_react': dict(ball=14.0, react=0.5, vmax=7.0),
    'fast_opp':   dict(ball=14.0, react=0.3, vmax=8.0),
}
REACH = 1.0
MAX_DIST = 40.0   # exploratory pass range
VEL_LAG = 3       # frames (0.3 s at 10 fps)


def opp_time(p, v, target, react, vmax):
    """Approximate time for an opponent at p moving with v to get within REACH of target."""
    if math.hypot(target[0] - p[0], target[1] - p[1]) <= REACH:
        return 0.0
    px, py = p[0] + v[0] * react, p[1] + v[1] * react
    d = max(0.0, math.hypot(target[0] - px, target[1] - py) - REACH)
    return react + d / vmax


def evaluate(carrier, target, opps, sc, samples=40):
    """opps: list of (position, velocity). Returns lane status, margin and receiver time on ball."""
    L = math.hypot(target[0] - carrier[0], target[1] - carrier[1])
    if L == 0 or L > MAX_DIST:
        return dict(within_range=False, intercepted=None, lane_margin_s=None, keeper_time_s=None)
    worst = math.inf
    for k in range(samples + 1):
        t = k / samples
        pt = (carrier[0] + t * (target[0] - carrier[0]), carrier[1] + t * (target[1] - carrier[1]))
        tb = t * L / sc['ball']
        for p, v in opps:
            worst = min(worst, opp_time(p, v, pt, sc['react'], sc['vmax']) - tb)
    arrive = L / sc['ball']
    first = min(opp_time(p, v, target, sc['react'], sc['vmax']) for p, v in opps)
    return dict(within_range=True, intercepted=worst <= 0, lane_margin_s=round(worst, 2),
                keeper_time_s=round(first - arrive, 2))


def status(measures, key, complete, truncated):
    if any(m[key] for m in measures):
        return 'open'
    if not complete:
        return 'unobserved'
    return 'not_open_before_release' if truncated else 'not_open_full_window'
