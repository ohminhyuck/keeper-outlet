"""Pick a balanced sample of scenes from every match and write compact replay data for docs/index.html."""
import json
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, 'src')
from clips import match_clips

d = pd.read_csv('outputs/scenes.csv')
d['group'] = np.where(d.pass_to_gk == 1, 'keeper_pass', np.where(d.gk_lane_open == 1, 'open_not_used', 'lane_cut'))
d = d[(d.keeper_detected == 1) & (d.carrier_detected == 1)]
rng = np.random.default_rng(5)
pick = []
for (m, g), sub in d.groupby(['match_id', 'group']):
    k = {'keeper_pass': 3, 'open_not_used': 3, 'lane_cut': 2}[g]
    pick.append(sub.sample(min(k, len(sub)), random_state=int(rng.integers(1e6))))
pick = pd.concat(pick)
print('scenes', len(pick), pick.group.value_counts().to_dict())
meta = {}
for mid in sorted(pick.match_id.unique()):
    mm = json.load(open(f'data/{mid}_match.json'))
    meta[str(mid)] = f"{mm['home_team']['short_name']} vs {mm['away_team']['short_name']}, {mm['date_time'][:10]}"
scenes = []
for mid, sub in pick.groupby('match_id'):
    clips = match_clips('data', str(mid), list(sub.event_id), pre=1.0, post=3.0)
    for _, r in sub.iterrows():
        c = clips[r.event_id]
        order = sorted({p[0] for f in c['frames'] for p in f['p']})
        idx = {k: i for i, k in enumerate(order)}
        frames = []
        for f in c['frames']:
            arr = [None] * len(order)
            for k, x, y, det, _, _ in f['p']:
                arr[idx[k]] = [round(x, 1), round(y, 1), det]
            frames.append(dict(t=f['t'], p=arr, b=[round(v, 1) for v in f['ball']] if f['ball'] else None,
                               m=f['margin']))
        scenes.append(dict(id=f"{mid}_{r.event_id}", match=meta[str(mid)], team=r.team, group=r.group,
                           pressure=r.pressure_m, margin0=r.gk_lane_margin_s, gk_time=r.gk_time_on_ball_s,
                           escape=int(r.escape_10s), loss=int(r.loss_5s), release=c['release'], end_type=c['end_type'],
                           players=[[c['players'][k]['n'], int(c['players'][k]['team'] == c['team_id']), int(c['players'][k]['gk'])] for k in order],
                           carrier=idx.get(c['carrier']), keeper=idx.get(c['keeper']),
                           target=idx.get(c['target']) if c['target'] in idx else None, frames=frames))
json.dump(scenes, open('outputs/explorer_scenes.json', 'w'), separators=(',', ':'))
print('bytes', len(json.dumps(scenes, separators=(',', ':'))))
