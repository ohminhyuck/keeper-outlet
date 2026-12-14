"""Which part of the keeper block carries the signal: where the keeper is, or whether he is connected?

M2 + keeper position   : gk_distance_m, gk_x
M2 + keeper connection : gk_lane_open, gk_lane_margin_s, gk_time_on_ball_s, gk_onward_exits, gk_nearest_opp_m
Same leave-one-match-out CV and match bootstrap as compare_models.py.
"""
import json
import pandas as pd
from compare_models import prepare, lomo_predictions, bootstrap_diff, BASE, OUTFIELD

POS = ['gk_distance_m', 'gk_x']
CONN = ['gk_lane_open', 'gk_lane_margin_s', 'gk_time_on_ball_s', 'gk_onward_exits', 'gk_nearest_opp_m']

d = prepare(pd.read_csv('outputs/scenes.csv'))
out = {}
for y in ['escape_10s', 'loss_5s']:
    m2 = lomo_predictions(d, BASE + OUTFIELD, y)
    r = {}
    for name, extra in [('position_only', POS), ('connection_only', CONN)]:
        p = lomo_predictions(d, BASE + OUTFIELD + extra, y)
        r[name] = bootstrap_diff(d, y, m2, p, reps=1000)
        print(y, name, {k: (round(v['diff'], 4), [round(x, 4) for x in v['ci95']]) for k, v in r[name].items()}, flush=True)
    out[y] = r
json.dump(out, open('outputs/ablation.json', 'w'), indent=2)
