"""What did the keeper do after receiving a pass from a defensive-third carrier?

For every scene where the carrier passed to the keeper, take the keeper's own next possession
and classify it: short (<25 m), medium (25-45 m) or long (>45 m) pass by targeted distance,
clearance, or lost/other. Report how often the next possession stayed with the team and the
escape / loss rates of the original scene. Used for the long-ball note in the README limitations.

Usage: python src/keeper_next_action.py
"""
import json

import numpy as np
import pandas as pd


def classify(end, dist):
    if end == 'clearance':
        return 'clearance'
    if end != 'pass':
        return 'lost/other'
    if pd.isna(dist):
        return 'pass, length unknown'
    return 'short <25m' if dist < 25 else 'medium 25-45m' if dist < 45 else 'long >45m'


def main():
    scenes = pd.read_csv('outputs/scenes.csv')
    rows = []
    for mid, sub in scenes[scenes.pass_to_gk == 1].groupby('match_id'):
        ev = pd.read_csv(f'data/{mid}_dynamic_events.csv', low_memory=False)
        meta = json.load(open(f'data/{mid}_match.json'))
        roles = {p['id']: p['player_role']['acronym'] for p in meta['players']}
        pp = ev[ev.event_type == 'player_possession'].sort_values(['period', 'frame_start'])
        for _, r in sub.iterrows():
            e = pp[pp.event_id == r.event_id].iloc[0]
            after = pp[(pp.period == e.period) & (pp.frame_start > e.frame_start)]
            if after.empty:
                continue
            k = after.iloc[0]
            if roles.get(int(k.player_id)) != 'GK' or int(k.team_id) != int(e.team_id):
                continue
            tx, ty = k.player_targeted_x_pass, k.player_targeted_y_pass
            dist = np.hypot(tx - k.x_end, ty - k.y_end) if pd.notna(tx) else np.nan
            nxt = after[after.frame_start > k.frame_start].head(1)
            kept = (not nxt.empty) and int(nxt.iloc[0].team_id) == int(e.team_id)
            rows.append(dict(match_id=mid, team=r.team, action=classify(k.end_type, dist), target_dist_m=dist,
                             next_possession_ours=int(kept), escape_10s=r.escape_10s, loss_5s=r.loss_5s))
    g = pd.DataFrame(rows)
    summary = g.groupby('action').agg(n=('team', 'size'), next_possession_ours=('next_possession_ours', 'mean'),
                                      escape_10s=('escape_10s', 'mean'), loss_5s=('loss_5s', 'mean')).round(3)
    print(summary)
    summary.to_csv('outputs/keeper_next_action.csv')


if __name__ == '__main__':
    main()
