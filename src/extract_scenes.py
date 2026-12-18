"""Extract defensive-third possession starts from every match and compute features + outcomes.

One row per field-player possession that starts in the team's defensive third.
All tracking features are measured at the possession start frame (t0), using only
frames at or before t0 (velocities are backward differences), so nothing after the
decision moment leaks into the inputs. Outcomes come from SkillCorner dynamic events.

Usage: python src/extract_scenes.py --data data --out outputs/scenes.csv
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path

import dynamic_lane as dyn

FPS = 10
VEL_LAG = 3          # 0.3 s backward difference for opponent velocity
CLOSE_LAG = 5        # 0.5 s for the "closing speed" of the nearest opponent
MAX_PASS = 40.0      # exploratory range for a pass option (same as the prototype)
ESCAPE_HORIZON = 10 * FPS
LOSS_HORIZON = 5 * FPS
FRAME_RE = re.compile(rb'^\{"frame": (\d+),')


def hyp(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def clearance(a, b, opps):
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 == 0:
        return 0.0
    best = math.inf
    for p in opps:
        t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
        best = min(best, math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy))
    return best


def load_frames(path, wanted):
    """Read only the tracking frames we need (the files are ~100 MB each)."""
    out = {}
    with open(path, 'rb') as f:
        for line in f:
            m = FRAME_RE.match(line)
            if m and int(m.group(1)) in wanted:
                out[int(m.group(1))] = json.loads(line)
    return out


def positions(record, sign, players):
    pts = {}
    for p in record['player_data']:
        x, y = p.get('x'), p.get('y')
        if p['player_id'] in players and isinstance(x, (int, float)) and isinstance(y, (int, float)):
            pts[p['player_id']] = (sign * x, sign * y, bool(p.get('is_detected')))
    return pts


def outcomes(event, team, possessions):
    """Use observed possession endpoints. Stoppage time is a proxy, not ball-out time."""
    start = int(event['frame_start'])
    escape = loss = False
    def stream():
        yield event
        for row in possessions:
            if row['period'] != event['period'] or int(row['frame_start']) <= start:
                continue
            if int(row['frame_start']) - start > max(ESCAPE_HORIZON, LOSS_HORIZON):
                break
            if row.get('game_interruption_before'):
                break
            yield row

    for row in stream():
        s = int(row['frame_start']) - start
        f = int(row['frame_end']) - start
        if int(row['team_id']) != team:
            loss = s <= LOSS_HORIZON
            break
        outside = ('middle_third', 'attacking_third')
        if ((s <= ESCAPE_HORIZON and row['third_start'] in outside) or
                (f <= ESCAPE_HORIZON and row['third_end'] in outside)):
            escape = True
        if row['game_interruption_after']:
            loss = f <= LOSS_HORIZON and row['game_interruption_after'].endswith('_against')
            break
    return escape, loss


def evaluate_lane(carrier, target, opps_pv, sc):
    return dyn.evaluate(carrier, target, opps_pv, sc)


def process_match(data_dir, match_id):
    meta = json.loads((data_dir / f'{match_id}_match.json').read_text())
    players = {p['id']: p for p in meta['players']}
    with open(data_dir / f'{match_id}_dynamic_events.csv', newline='') as f:
        events = list(csv.DictReader(f))
    possessions = sorted((e for e in events if e['event_type'] == 'player_possession'),
                         key=lambda e: (int(e['period']), int(e['frame_start'])))
    cands = [e for e in possessions if e['third_start'] == 'defensive_third'
             and int(e['player_id']) in players
             and players[int(e['player_id'])]['player_role']['acronym'] != 'GK']
    wanted = set()
    for e in cands:
        f0 = int(e['frame_start'])
        wanted.update((f0, f0 - VEL_LAG, f0 - CLOSE_LAG))
    frames = load_frames(data_dir / f'{match_id}_tracking_extrapolated.jsonl', wanted)
    half_len = meta['pitch_length'] / 2
    rows, skipped = [], {}

    def skip(reason):
        skipped[reason] = skipped.get(reason, 0) + 1

    main = dyn.SCENARIOS['main']
    for e in cands:
        f0, team, cid = int(e['frame_start']), int(e['team_id']), int(e['player_id'])
        rec = frames.get(f0)
        if rec is None:
            skip('missing_frame'); continue
        sign = 1 if e['attacking_side'] == 'left_to_right' else -1
        pts = positions(rec, sign, players)
        own = {k: v for k, v in pts.items() if players[k]['team_id'] == team}
        opp = {k: v for k, v in pts.items() if players[k]['team_id'] != team}
        if len(own) != 11 or len(opp) != 11 or cid not in own:
            skip('incomplete_frame'); continue
        gk_ids = [k for k in own if players[k]['player_role']['acronym'] == 'GK']
        if len(gk_ids) != 1:
            skip('no_keeper'); continue
        gk = own[gk_ids[0]]
        c = own[cid]
        if c[0] > -meta['pitch_length'] / 6:
            skip('tracking_outside_def_third'); continue
        prev = frames.get(f0 - VEL_LAG)
        prev_pts = positions(prev, sign, players) if prev else {}
        vel = {k: (((v[0] - prev_pts[k][0]) / (VEL_LAG / FPS), (v[1] - prev_pts[k][1]) / (VEL_LAG / FPS))
                   if k in prev_pts else (0.0, 0.0)) for k, v in opp.items()}
        opp_xy = [v[:2] for v in opp.values()]
        opp_pv = [(opp[k][:2], vel[k]) for k in opp]
        dists = sorted((hyp(c, v), k) for k, v in opp.items())
        pressure, nearest = dists[0]
        old = frames.get(f0 - CLOSE_LAG)
        closing = None
        if old:
            op = positions(old, sign, players)
            if cid in op and nearest in op:
                closing = (hyp(op[cid], op[nearest]) - pressure) / (CLOSE_LAG / FPS)
        mates = {k: v for k, v in own.items() if k not in (cid, gk_ids[0])}
        support = min(hyp(c, v) for v in mates.values())
        # passing structure to outfield teammates (moving-opponent model, same as keeper lane)
        open_mates, open_forward = 0, 0
        for k, v in mates.items():
            if hyp(c, v) > MAX_PASS:
                continue
            r = evaluate_lane(c[:2], v[:2], opp_pv, main)
            if r['within_range'] and not r['intercepted']:
                open_mates += 1
                if v[0] > c[0] + 5:
                    open_forward += 1
        # keeper structure
        gk_r = evaluate_lane(c[:2], gk[:2], opp_pv, main)
        gk_open = bool(gk_r['within_range'] and not gk_r['intercepted'])
        # keeper's onward options: same moving-opponent lane model as every other lane
        exits = 0
        for v in mates.values():
            if v[0] >= gk[0] + 5 and hyp(gk, v) <= MAX_PASS:
                r = evaluate_lane(gk[:2], v[:2], opp_pv, main)
                exits += int(r['within_range'] and not r['intercepted'])
        nearest_to_gk = min(hyp(gk, v) for v in opp.values())
        escape, loss = outcomes(e, team, possessions)
        target = int(e['player_targeted_id']) if e['player_targeted_id'] else None
        rows.append(dict(
            match_id=match_id, event_id=e['event_id'], period=int(e['period']), frame=f0,
            team=e['team_shortname'], start_type=e['start_type'],
            phase=e['team_in_possession_phase_type'],
            score_diff=int(e['team_score'] or 0) - int(e['opponent_team_score'] or 0),
            carrier_x=round(c[0] + half_len, 2), carrier_abs_y=round(abs(c[1]), 2),
            pressure_m=round(pressure, 2), closing_mps=None if closing is None else round(closing, 2),
            opp_within_5m=sum(d <= 5 for d, _ in dists), opp_within_10m=sum(d <= 10 for d, _ in dists),
            nearest_support_m=round(support, 2),
            open_outfield_lanes=open_mates, open_forward_lanes=open_forward,
            gk_distance_m=round(hyp(c, gk), 2), gk_x=round(gk[0] + half_len, 2),
            gk_lane_open=int(gk_open),
            gk_lane_margin_s=gk_r['lane_margin_s'], gk_time_on_ball_s=gk_r['keeper_time_s'],
            gk_static_clearance_m=round(clearance(c[:2], gk[:2], opp_xy), 2),
            gk_onward_exits=exits, gk_nearest_opp_m=round(nearest_to_gk, 2),
            keeper_detected=int(gk[2]), carrier_detected=int(c[2]),
            end_type=e['end_type'], pass_to_gk=int(target == gk_ids[0]),
            release_s=round((int(e['frame_end']) - f0) / FPS, 1),
            escape_10s=int(escape), loss_5s=int(loss)))
    return rows, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default='outputs/scenes.csv')
    a = ap.parse_args()
    data_dir = Path(a.data)
    ids = sorted({p.name.split('_')[0] for p in data_dir.glob('*_match.json')})
    allrows, log = [], {}
    for mid in ids:
        rows, skipped = process_match(data_dir, mid)
        allrows += rows
        log[mid] = dict(scenes=len(rows), skipped=skipped)
        print(mid, len(rows), skipped, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0]))
        w.writeheader(); w.writerows(allrows)
    Path(a.out).with_suffix('.log.json').write_text(json.dumps(log, indent=2))
    print('total', len(allrows))


if __name__ == '__main__':
    main()
