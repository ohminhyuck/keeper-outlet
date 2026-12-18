"""Post-match review list: which defensive-third build-up moments should a coach re-watch?

Give it one match in SkillCorner open-data format (tracking + dynamic events + match json) and it
writes a CSV of scenes with the game clock, the carrier, the keeper-lane verdict from the
moving-opponent model, what the carrier did, and what happened next. Nothing is ranked or scored:
the flags are plain filters so the analyst decides what to watch.

Flags
  open_keeper_not_used_lost   keeper lane open, ball played elsewhere, lost within 5 s
  keeper_used_then_long       ball played to the keeper, whose next action was a pass of 45 m
                              or more or a clearance
  keeper_used_lost            ball played to the keeper and lost within 5 s

It uses the same scene extraction as the analysis, so the verdicts match outputs/scenes.csv.

Usage: PYTHONPATH=src python src/review_match.py --data data --match 1886347 [--all]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from extract_scenes import process_match


def keeper_next(possessions, i, team, roles):
    """The keeper's own next possession after scene i, if the ball reached him."""
    e = possessions[i]
    for k in possessions[i + 1:]:
        if k['period'] != e['period'] or int(k['frame_start']) <= int(e['frame_start']):
            continue
        if k['team_id'] != team or roles.get(k['player_id']) != 'GK':
            return None
        if k['end_type'] == 'clearance':
            return 'clearance', None
        tx, ty = k['player_targeted_x_pass'], k['player_targeted_y_pass']
        if k['end_type'] == 'pass' and tx and ty:
            d = float(np.hypot(float(tx) - float(k['x_end']), float(ty) - float(k['y_end'])))
            return ('long pass' if d >= 45 else 'pass'), round(d, 1)
        return k['end_type'] or 'other', None
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', default='data')
    ap.add_argument('--match', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--all', action='store_true', help='write every scene, not only flagged ones')
    a = ap.parse_args()
    data_dir = Path(a.data)
    rows, _ = process_match(data_dir, a.match)
    meta = json.loads((data_dir / f'{a.match}_match.json').read_text())
    roles = {str(p['id']): p['player_role']['acronym'] for p in meta['players']}
    with open(data_dir / f'{a.match}_dynamic_events.csv', newline='') as f:
        events = list(csv.DictReader(f))
    by_id = {e['event_id']: e for e in events}
    poss = sorted((e for e in events if e['event_type'] == 'player_possession'),
                  key=lambda e: (int(e['period']), int(e['frame_start'])))
    index = {e['event_id']: i for i, e in enumerate(poss)}

    out = []
    for r in rows:
        e = by_id[str(r['event_id'])]
        flags = []
        nxt = None
        if r['pass_to_gk']:
            nxt = keeper_next(poss, index[e['event_id']], e['team_id'], roles)
            if nxt and nxt[0] in ('long pass', 'clearance'):
                flags.append('keeper_used_then_long')
            if r['loss_5s']:
                flags.append('keeper_used_lost')
        elif r['gk_lane_open'] and r['loss_5s']:
            flags.append('open_keeper_not_used_lost')
        if not flags and not a.all:
            continue
        out.append(dict(
            period=e['period'], clock=f"{int(e['minute_start']):02d}:{int(e['second_start']):02d}",
            frame=r['frame'], team=e['team_shortname'], carrier=e['player_name'],
            opponent_distance_m=r['pressure_m'], keeper_lane=('open' if r['gk_lane_open'] else 'cut'),
            keeper_lane_margin_s=r['gk_lane_margin_s'], keeper_time_on_ball_s=r['gk_time_on_ball_s'],
            action=('pass to keeper' if r['pass_to_gk'] else r['end_type']),
            keeper_next=(f'{nxt[0]} {nxt[1]} m' if nxt and nxt[1] is not None else (nxt[0] if nxt else '')),
            lost_within_5s=r['loss_5s'], left_third_within_10s=r['escape_10s'], flags=';'.join(flags)))
    path = Path(a.out or f'outputs/review_{a.match}.csv')
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]) if out else ['period'])
        w.writeheader()
        w.writerows(out)
    counts = {}
    for o in out:
        for fl in o['flags'].split(';'):
            if fl:
                counts[fl] = counts.get(fl, 0) + 1
    print(f'{len(rows)} scenes, {len(out)} written to {path}', counts)


if __name__ == '__main__':
    main()
