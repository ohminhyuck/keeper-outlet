"""Result 2: what does passing to an open keeper buy, and what does it cost?

Population (fixed before running): scenes where the carrier-to-keeper lane is open at the
possession start (moving-opponent model) and the possession ends with a pass.
Treatment: the pass goes to the keeper (1) vs to anyone else (0).

Estimator: augmented inverse-probability weighting for the effect on the scenes that used the
keeper (ATT). Both nuisance models (propensity, control outcome) are logistic regressions on every
pre-decision feature and are cross-fitted leave-one-match-out: each scene is scored by models that
never saw its match. 95% intervals: 10,000 match-level bootstrap draws over the fixed cross-fitted
scores (models are not refitted inside each draw).

Outcomes, all read from the SkillCorner event stream, following the team's own possessions from
the scene until the opponent gains possession, play stops, or the period ends:
  loss_{5,10,20}s  opponent possession or a stoppage awarded against us within the window.
                   A stoppage in our favour ends follow-up (censoring), so these are losses
                   before a favourable stoppage, not uninterrupted spells.
  escape_10s       the team has the ball outside its defensive third within 10 s.
  att_third        any own possession reaches the attacking third before follow-up ends.
  shot             an own possession ends in a shot (end_type == 'shot') before follow-up ends.
This is observational: players pick the keeper when it looks safe, and body shape or the
keeper's call are not in the data.

Usage: PYTHONPATH=src python src/keeper_choice.py
"""
import csv
import json
import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_models import BASE, OUTFIELD, KEEPER, prepare

X = BASE + OUTFIELD + [k for k in KEEPER if k != 'gk_lane_open']  # lane_open is 1 for everyone here
CLIP = (0.02, 0.98)
FPS = 10
DRAWS = 10_000


def fit_prob(Xm, y):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    m.fit(Xm, y)
    return m


def follow_up(data_dir, pop):
    """Add outcome columns by walking each scene's own possessions in the event stream."""
    out = []
    for mid, g in pop.groupby('match_id'):
        with open(f'{data_dir}/{mid}_dynamic_events.csv', newline='') as f:
            ev = [e for e in csv.DictReader(f) if e['event_type'] == 'player_possession']
        ev.sort(key=lambda e: (int(e['period']), int(e['frame_start'])))
        pos = {e['event_id']: i for i, e in enumerate(ev)}
        seq = 0
        for i, u in enumerate(ev):  # attack id: same team, no stoppage in between
            if (not i or u['period'] != ev[i - 1]['period'] or u['team_id'] != ev[i - 1]['team_id']
                    or ev[i - 1]['game_interruption_after'] or u['game_interruption_before']):
                seq += 1
            u['_seq'] = seq
        for idx, r in g.iterrows():
            j = pos[str(r.event_id)]
            e = ev[j]
            t0, team = int(e['frame_start']), e['team_id']
            kind, dt, att, shot, reason = 'end', math.inf, 0, 0, ''
            for k in range(j, len(ev)):
                u = ev[k]
                s, fe = int(u['frame_start']) - t0, int(u['frame_end']) - t0
                if u['period'] != e['period']:
                    break
                if k != j and s <= 0:
                    continue
                if k != j and u['game_interruption_before']:
                    kind = 'break'
                    break
                if u['team_id'] != team:
                    kind, dt = 'opp', s
                    break
                if 'attacking_third' in (u['third_start'], u['third_end']):
                    att = 1
                if u['end_type'] == 'shot':
                    shot = 1
                if u['game_interruption_after']:
                    reason = u['game_interruption_after']
                    kind = 'against' if reason.endswith('_against') else 'break'
                    dt = fe
                    break
            out.append(dict(ix=idx, kind=kind, dt=dt, att_third=att, shot=shot, stop_reason=reason,
                            attack_id=f'{mid}_{e["_seq"]}', ev_pos=j, first_pass_ok=int(e['pass_outcome'] == 'successful')))
    o = pd.DataFrame(out).set_index('ix')
    pop = pop.join(o)
    for h in (5, 10, 20):
        pop[f'loss_{h}s_ev'] = ((pop.dt <= h * FPS) & pop.kind.isin(['opp', 'against'])).astype(int)
    pop['loss5_failed_first'] = pop['loss_5s_ev'] * (1 - pop['first_pass_ok'])
    pop['loss5_after_success'] = pop['loss_5s_ev'] * pop['first_pass_ok']
    pop['first_in_attack'] = ~pop.sort_values(['match_id', 'ev_pos']).duplicated('attack_id')
    return pop


def scores(d, outcomes):
    """Cross-fitted (leave-one-match-out) AIPW influence scores for the ATT."""
    t = d['pass_to_gk'].values
    ps = np.zeros(len(d))
    mu0 = {y: np.zeros(len(d)) for y in outcomes}
    for m in d['match_id'].unique():
        te = (d['match_id'] == m).values
        tr = ~te
        ps[te] = fit_prob(d.loc[tr, X], t[tr]).predict_proba(d.loc[te, X])[:, 1]
        c = tr & (t == 0)
        for y in outcomes:
            yy = d.loc[c, y].values
            mu0[y][te] = yy.mean() if yy.min() == yy.max() else fit_prob(d.loc[c, X], yy).predict_proba(d.loc[te, X])[:, 1]
    ps = np.clip(ps, *CLIP)
    w = ps / (1 - ps)
    z = {y: (t - w * (1 - t)) * (d[y].values - mu0[y]) for y in outcomes}
    return t, ps, z


def summarise(d, outcomes, seed=11, pairs=()):
    d = d.reset_index(drop=True)
    t, ps, z = scores(d, outcomes)
    ids = np.unique(d['match_id'])
    G = (ids[:, None] == d['match_id'].values).astype(float)
    B = np.random.default_rng(seed).multinomial(len(ids), np.ones(len(ids)) / len(ids), DRAWS)
    nT = G @ t
    res = {'n': int(len(d)), 'n_keeper_passes': int(t.sum()), 'n_matches': int(len(ids))}
    draws = {}
    for y in outcomes:
        zy = G @ z[y]
        att = zy.sum() / nT.sum()
        draws[y] = (B @ zy) / (B @ nT)
        draws[y + '_treated'] = (B @ (G @ (t * d[y].values))) / (B @ nT)
        tr = d.loc[t == 1, y].mean()
        res[y] = dict(treated_rate=float(tr), counterfactual_rate=float(tr - att), att=float(att),
                      ci95=[float(x) for x in np.percentile(draws[y], [2.5, 97.5])],
                      raw_difference=float(tr - d.loc[t == 0, y].mean()),
                      treated_events=int(d.loc[t == 1, y].sum()))
    for a, b in pairs:
        diff = res[a]['att'] - res[b]['att']
        res[f'{a}_minus_{b}'] = dict(diff=float(diff), ci95=[float(x) for x in np.percentile(draws[a] - draws[b], [2.5, 97.5])])
    res['propensity'] = dict(treated_median=float(np.median(ps[t == 1])), control_median=float(np.median(ps[t == 0])))
    res['max_abs_weighted_smd'] = max_smd(d, ps)
    return res, draws


def max_smd(d, ps):
    t = d['pass_to_gk'].values == 1
    w = (ps / (1 - ps))[~t]
    out = 0.0
    for c in X:
        a, b = d.loc[t, c].values, d.loc[~t, c].values
        sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) or 1
        out = max(out, abs(a.mean() - np.average(b, weights=w)) / sd)
    return round(float(out), 3)


def e_value(rr):
    rr = 1 / rr if rr < 1 else rr
    return float(rr + math.sqrt(rr * (rr - 1)))


def main():
    d = prepare(pd.read_csv('outputs/scenes.csv'))
    pop = d[(d['gk_lane_open'] == 1) & (d['end_type'] == 'pass')].reset_index(drop=True)
    pop = follow_up('data', pop)
    # sanity: event-based 5 s loss must equal the scene label
    assert (pop['loss_5s_ev'] == pop['loss_5s']).all(), 'loss definitions disagree'
    main_y = ['loss_5s', 'loss_10s_ev', 'loss_20s_ev', 'escape_10s', 'att_third', 'shot',
              'loss5_failed_first', 'loss5_after_success']
    out = {}
    out['all_scenes'], dr = summarise(pop, main_y, pairs=[('loss_20s_ev', 'loss_5s')])
    r = out['all_scenes']['loss_5s']
    rr_draws = dr['loss_5s_treated'] / (dr['loss_5s_treated'] - dr['loss_5s'])  # both sides vary
    rr = r['treated_rate'] / r['counterfactual_rate']
    rr_hi = float(np.percentile(rr_draws, 97.5))
    out['loss_5s_risk_ratio'] = dict(rr=rr, ci95=[float(np.percentile(rr_draws, 2.5)), rr_hi],
                                     e_value=e_value(rr), e_value_ci=e_value(rr_hi))
    tot, ok_part = out['all_scenes']['loss_5s']['att'], out['all_scenes']['loss5_after_success']['att']
    out['first_pass_decomposition'] = dict(  # exact: total = (failed-first part) + (after-success part)
        total=tot, after_success_part=ok_part, failed_first_part=tot - ok_part, share_failed_first=(tot - ok_part) / tot)
    first = pop[pop['first_in_attack']]
    out['first_scene_per_attack'], _ = summarise(first, ['loss_5s', 'escape_10s', 'att_third', 'shot'])
    ok = pop[pop['first_pass_ok'] == 1]
    out['first_pass_successful_only'], _ = summarise(ok, ['loss_5s'])
    for name, lo, hi in [('opp_within_5m', -1, 5), ('opp_5_10m', 5, 10), ('opp_over_10m', 10, 999)]:
        sub = pop[(pop['pressure_m'] > lo) & (pop['pressure_m'] <= hi)]
        out[name], _ = summarise(sub, ['loss_5s', 'escape_10s', 'att_third'])
    out['stoppage_reasons_20s'] = {str(k): v for k, v in pop[pop.loss_20s_ev.eq(1) & pop.kind.eq('against')]
                                   .groupby(['pass_to_gk', 'stop_reason']).size().items()}
    with open('outputs/keeper_choice.json', 'w') as f:
        json.dump(out, f, indent=2)
    for k, v in out.items():
        if not isinstance(v, dict) or 'n' not in v:
            print(k, v)
            continue
        print(k, 'n', v['n'], 'keeper', v['n_keeper_passes'], 'max SMD', v['max_abs_weighted_smd'])
        for y, r in v.items():
            if isinstance(r, dict) and 'att' in r:
                print(f"   {y}: {r['treated_rate']*100:.2f} vs {r['counterfactual_rate']*100:.2f}  "
                      f"ATT {r['att']*100:+.2f} [{r['ci95'][0]*100:+.2f}, {r['ci95'][1]*100:+.2f}]")
            elif isinstance(r, dict) and 'diff' in r:
                print(f"   {y}: {r['diff']*100:+.2f} [{r['ci95'][0]*100:+.2f}, {r['ci95'][1]*100:+.2f}]")


if __name__ == '__main__':
    main()
