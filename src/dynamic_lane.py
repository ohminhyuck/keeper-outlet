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


# --- General-purpose public wrapper (exact same physics as evaluate) ---
from dataclasses import dataclass


@dataclass(frozen=True)
class PassLaneResult:
    within_range: bool
    is_open: bool | None
    lane_margin_s: float | None
    receiver_time_s: float | None
    pass_distance_m: float


def evaluate_pass_lane(
    passer_xy,
    receiver_xy,
    opp_xy,
    opp_vel=None,
    *,
    scenario='main',
    ball_speed_mps=None,
    reaction_s=None,
    opp_speed_mps=None,
    samples=40,
):
    """Evaluate any passer-to-receiver ground pass using dynamic_lane.evaluate."""
    def pair(value, velocity=False):
        x, y = map(float, value)
        if velocity:
            x, y = (0.0 if math.isnan(a) else a for a in (x, y))
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Expected two finite coordinates")
        return x, y

    p_xy, r_xy = pair(passer_xy), pair(receiver_xy)
    dist = math.hypot(r_xy[0] - p_xy[0], r_xy[1] - p_xy[1])
    if not isinstance(samples, int) or isinstance(samples, bool) or samples < 1:
        raise ValueError("samples must be a positive integer")
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    sc = dict(SCENARIOS[scenario])
    for key, value in (("ball", ball_speed_mps), ("react", reaction_s), ("vmax", opp_speed_mps)):
        if value is not None:
            sc[key] = float(value)
        if not math.isfinite(sc[key]) or sc[key] < 0 or (key != "react" and sc[key] == 0):
            raise ValueError(f"Invalid {key} parameter")
    opps_pos = [pair(o) for o in opp_xy]
    opps_vel = ([(0.0, 0.0)] * len(opps_pos) if opp_vel is None
                else [pair(v, True) for v in opp_vel])
    if len(opps_pos) != len(opps_vel):
        raise ValueError("opp_vel must have one velocity per opponent")
    if not opps_pos:
        if dist == 0 or dist > MAX_DIST:
            return PassLaneResult(False, None, None, None, dist)
        return PassLaneResult(True, True, math.inf, math.inf, dist)

    raw = evaluate(p_xy, r_xy, list(zip(opps_pos, opps_vel)), sc, samples=samples)
    is_open = None if raw['intercepted'] is None else (not raw['intercepted'])
    return PassLaneResult(
        within_range=raw['within_range'],
        is_open=is_open,
        lane_margin_s=raw['lane_margin_s'],
        receiver_time_s=raw['keeper_time_s'],
        pass_distance_m=dist,
    )
