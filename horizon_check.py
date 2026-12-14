"""Sensitivity: does the keeper's escape cost disappear if we wait longer (15 s, 20 s)?"""
import csv, json
import numpy as np
import pandas as pd
import extract_scenes as ex
from compare_models import prepare
import keeper_choice as kc

d = prepare(pd.read_csv('outputs/scenes.csv'))
cache = {}
def events(mid):
    if mid not in cache:
        with open(f'data/{mid}_dynamic_events.csv', newline='') as f:
            ev = list(csv.DictReader(f))
        pos = sorted((e for e in ev if e['event_type'] == 'player_possession'), key=lambda e: (int(e['period']), int(e['frame_start'])))
        cache[mid] = ({e['event_id']: e for e in pos}, pos)
    return cache[mid]
out = {}
for sec in (15, 20):
    ex.ESCAPE_HORIZON = sec * ex.FPS
    col = f'escape_{sec}s'
    vals = []
    for _, r in d.iterrows():
        byid, pos = events(str(r.match_id))
        e = byid[r.event_id]
        vals.append(int(ex.outcomes(e, int(e['team_id']), pos)[0]))
    d[col] = vals
pop = d[(d.gk_lane_open == 1) & (d.end_type == 'pass')].reset_index(drop=True)
for col in ['escape_10s', 'escape_15s', 'escape_20s']:
    p, _ = kc.att_aipw(pop, col)
    rng = np.random.default_rng(3); g = {m: pop.index[pop.match_id == m] for m in pop.match_id.unique()}; ids = list(g)
    draws = [kc.att_aipw(pop.loc[np.concatenate([g[m] for m in rng.choice(ids, len(ids))])].reset_index(drop=True), col)[0]['att'] for _ in range(300)]
    p['ci95'] = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
    out[col] = p
    print(col, f"keeper {p['treated_rate']:.3f} vs {p['counterfactual_rate']:.3f} ATT {p['att']:+.3f} [{p['ci95'][0]:+.3f},{p['ci95'][1]:+.3f}]", flush=True)
json.dump(out, open('outputs/keeper_choice_horizon.json', 'w'), indent=2)
