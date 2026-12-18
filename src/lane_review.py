"""Compare static clearance, zero starting velocity and measured velocity.
All positions are in metres, velocity in m/s, time in seconds.
"""
from dataclasses import dataclass
from math import hypot, isfinite
from dynamic_lane import evaluate_pass_lane, opp_time, SCENARIOS, PassLaneResult

@dataclass(frozen=True)
class LaneReview:
    clearance_m: float
    clear_by_distance: bool | None
    zero_velocity: PassLaneResult
    moving: PassLaneResult
    critical_opponent: int | None
    critical_xy: tuple[float,float] | None
    ball_arrival_s: float | None
    opponent_arrival_s: float | None

def review_lane(passer_xy, receiver_xy, opp_xy, opp_vel, *, clearance_m=2.0, scenario='main', samples=40):
    """Use the model's minimum time margin to identify the critical point.
    Index is zero-based; ties select the earliest sample then the first opponent.
    Critical does not imply observed interception. Velocities must be measured.
    """
    if not isfinite(clearance_m) or clearance_m<0:
        raise ValueError('clearance_m must be finite and nonnegative')
    a,b=tuple(map(float,passer_xy)),tuple(map(float,receiver_xy))
    pos=[tuple(map(float,p)) for p in opp_xy]
    if opp_vel is None:raise ValueError('supply velocities explicitly')
    vel=[tuple(map(float,v)) for v in opp_vel]
    if not all(isfinite(t) for v in vel for t in v):raise ValueError('finite velocities required')
    mv=evaluate_pass_lane(a,b,pos,vel,scenario=scenario,samples=samples)
    zero=evaluate_pass_lane(a,b,pos,scenario=scenario,samples=samples)
    dx,dy=b[0]-a[0],b[1]-a[1]
    def distance(p):
        x,y=p[0]-a[0],p[1]-a[1]
        t=min(1,max(0,(x*dx+y*dy)/(dx*dx+dy*dy))) if dx or dy else 0
        return hypot(x-dx*t,y-dy*t)
    dist=min(map(distance,pos),default=float('inf'))
    clear=dist>clearance_m if mv.within_range else None
    if not pos or not mv.within_range:
        return LaneReview(dist,clear,zero,mv,None,None,None,None)
    sc=SCENARIOS[scenario]
    best=None
    for i in range(samples+1):
        u=i/samples
        point=(a[0]+u*dx,a[1]+u*dy)
        tb=u*mv.pass_distance_m/sc['ball']
        for j,(p,v) in enumerate(zip(pos,vel)):
            td=opp_time(p,v,point,sc['react'],sc['vmax'])
            if best is None or td-tb<best[0]:
                best=(td-tb,j,point,tb,td)
    return LaneReview(dist,clear,zero,mv,*best[1:])

def review_options(passer_xy, receivers, opp_xy, opp_vel, **kwargs):
    """Named targets in, named reviews out. No ranking or coaching weights."""
    a=tuple(passer_xy)
    pos=[tuple(x) for x in opp_xy]
    vel=[tuple(x) for x in opp_vel]
    return {key:review_lane(a,b,pos,vel,**kwargs) for key,b in receivers.items()}
