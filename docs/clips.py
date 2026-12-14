"""Extract short tracking clips around a possession start (for the video and the scene explorer).

A clip covers PRE seconds before to POST seconds after the possession start, in the
team's attacking direction (own goal on the left). Each frame carries every player's
position, whether the tracking actually detected them, the ball, and the lane margin
from carrier to keeper under the moving-opponent model (velocity from the previous 0.3 s).
"""
import csv
import json
import math
import re
from pathlib import Path

import dynamic_lane as dyn

FPS = 10
FRAME_RE = re.compile(rb'^\{"frame": (\d+),')


def load_frames(path, wanted):
    out = {}
    with open(path, 'rb') as f:
        for line in f:
            m = FRAME_RE.match(line)
            if m and int(m.group(1)) in wanted:
                out[int(m.group(1))] = json.loads(line)
    return out


def match_clips(data_dir, match_id, event_ids, pre=1.0, post=3.0):
    data_dir = Path(data_dir)
    meta = json.loads((data_dir / f'{match_id}_match.json').read_text())
    players = {p['id']: p for p in meta['players']}
    with open(data_dir / f'{match_id}_dynamic_events.csv', newline='') as f:
        events = {e['event_id']: e for e in csv.DictReader(f)}
    a, b = int(pre * FPS), int(post * FPS)
    wanted = set()
    for eid in event_ids:
        f0 = int(events[eid]['frame_start'])
        wanted.update(range(f0 - a - dyn.VEL_LAG, f0 + b + 1))
    frames = load_frames(data_dir / f'{match_id}_tracking_extrapolated.jsonl', wanted)
    clips = {}
    for eid in event_ids:
        e = events[eid]
        f0, team, cid = int(e['frame_start']), int(e['team_id']), int(e['player_id'])
        sign = 1 if e['attacking_side'] == 'left_to_right' else -1
        gk = next(k for k, p in players.items() if p['team_id'] == team and p['player_role']['acronym'] == 'GK'
                  and k in {q['player_id'] for q in frames.get(f0, {'player_data': []})['player_data']})

        def pos(rec):
            return {p['player_id']: (sign * p['x'], sign * p['y'], bool(p.get('is_detected')))
                    for p in rec['player_data'] if p['player_id'] in players and isinstance(p.get('x'), (int, float))}
        seq = []
        for f in range(f0 - a, f0 + b + 1):
            rec = frames.get(f)
            if rec is None:
                continue
            now = pos(rec)
            prev = pos(frames[f - dyn.VEL_LAG]) if (f - dyn.VEL_LAG) in frames else {}
            opp = [(v[:2], ((v[0] - prev[k][0]) / .3, (v[1] - prev[k][1]) / .3) if k in prev else (0.0, 0.0))
                   for k, v in now.items() if players[k]['team_id'] != team]
            margin = None
            if cid in now and gk in now and opp:
                r = dyn.evaluate(now[cid][:2], now[gk][:2], opp, dyn.SCENARIOS['main'])
                margin = r['lane_margin_s']
            ball = rec.get('ball_data') or {}
            bxy = [round(sign * ball['x'], 2), round(sign * ball['y'], 2)] if isinstance(ball.get('x'), (int, float)) else None
            seq.append(dict(t=round((f - f0) / FPS, 1),
                            p=[[k, round(v[0], 2), round(v[1], 2), int(v[2]), round(now[k][0] - prev[k][0], 2) if k in prev else 0,
                                round(now[k][1] - prev[k][1], 2) if k in prev else 0] for k, v in now.items()],
                            ball=bxy, margin=margin))
        clips[eid] = dict(match_id=match_id, event_id=eid, team_id=team, carrier=cid, keeper=gk,
                          release=round((int(e['frame_end']) - f0) / FPS, 1),
                          end_type=e['end_type'], target=int(e['player_targeted_id']) if e['player_targeted_id'] else None,
                          frames=seq,
                          players={k: dict(n=players[k]['number'], team=players[k]['team_id'],
                                           gk=players[k]['player_role']['acronym'] == 'GK') for k in players})
    return clips
