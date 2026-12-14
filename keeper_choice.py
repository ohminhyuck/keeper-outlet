"""Secondary analysis: what does actually using the open keeper buy, and what does it cost?

Population (fixed before running): scenes where the carrier-to-keeper lane is open at the
possession start (moving-opponent model) and the possession ends with a pass.
Treatment: the pass goes to the keeper (1) vs to anyone else (0).
Outcomes: loss_5s, escape_10s.
Estimator: augmented inverse-probability weighting (doubly robust), average effect on the
scenes that used the keeper (ATT). Nuisance models: logistic regressions on every pre-decision
feature (pressure, location, start type, score, outfield lanes, keeper block).
95% CIs: bootstrap over matches (each draw refits both models).
This is still observational: players pick the keeper when it looks safe, so residual confounding
by things the tracking cannot see (body shape, the keeper's call) remains.

Usage: PYTHONPATH=src python src/keeper_choice.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_models import BASE, OUTFIELD, KEEPER, prepare

X = BASE + OUTFIELD + [k for k in KEEPER if k != 'gk_lane_open']  # lane_open is 1 for everyone here
CLIP = (0.02, 0.98)


def fit_prob(Xm, y):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    m.fit(Xm, y)
    return m


def att_aipw(d, y):
    t = d['pass_to_gk'].values
    ps = np.clip(fit_prob(d[X], t).predict_proba(d[X])[:, 1], *CLIP)
    ctrl = d[t == 0]
    mu0 = fit_prob(ctrl[X], ctrl[y]).predict_proba(d[X])[:, 1]
    yv = d[y].values
    n1 = t.sum()
    # ATT: mean over treated of Y - mu0, plus weighted residual correction from controls
    w = ps / (1 - ps)
    corr = (w * (1 - t) * (yv - mu0)).sum() / n1
    att = ((t * (yv - mu0)).sum() / n1) - corr
    treated_mean = yv[t == 1].mean()
    return dict(att=float(att), treated_rate=float(treated_mean),
                counterfactual_rate=float(treated_mean - att)), ps


def smd(d, w_ctrl):
    out = {}
    t = d['pass_to_gk'] == 1
    for c in X:
        a, b = d.loc[t, c], d.loc[~t, c]
        sd = np.sqrt((a.var() + b.var()) / 2) or 1
        raw = (a.mean() - b.mean()) / sd
        wb = np.average(b, weights=w_ctrl)
        out[c] = dict(raw=round(float(raw), 3), weighted=round(float((a.mean() - wb) / sd), 3))
    return out


def run(d, reps=1000, seed=11):
    res = {'n': int(len(d)), 'n_keeper_passes': int(d['pass_to_gk'].sum()), 'n_matches': int(d['match_id'].nunique())}
    rng = np.random.default_rng(seed)
    groups = {m: d.index[d['match_id'] == m] for m in d['match_id'].unique()}
    ids = list(groups)
    for y in ['loss_5s', 'escape_10s']:
        point, ps = att_aipw(d, y)
        draws = []
        for _ in range(reps):
            s = d.loc[np.concatenate([groups[m] for m in rng.choice(ids, len(ids))])].reset_index(drop=True)
            if s['pass_to_gk'].sum() < 20:
                continue
            draws.append(att_aipw(s, y)[0]['att'])
        point['ci95'] = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
        point['p_two_sided'] = float(min(1, 2 * min(np.mean(np.array(draws) >= 0), np.mean(np.array(draws) <= 0))))
        point['raw_difference'] = float(d.loc[d.pass_to_gk == 1, y].mean() - d.loc[d.pass_to_gk == 0, y].mean())
        res[y] = point
    t = d['pass_to_gk'].values
    res['propensity'] = dict(treated_median=float(np.median(ps[t == 1])), control_median=float(np.median(ps[t == 0])),
                             treated_below_0_05=int((ps[t == 1] < 0.05).sum()))
    res['balance'] = smd(d, (ps / (1 - ps))[t == 0])
    return res


def main():
    d = prepare(pd.read_csv('outputs/scenes.csv'))
    pop = d[(d['gk_lane_open'] == 1) & (d['end_type'] == 'pass')].reset_index(drop=True)
    out = {'all_pressure': run(pop)}
    for name, lo, hi in [('opp_within_5m', 0, 5), ('opp_5_10m', 5, 10), ('opp_over_10m', 10, 99)]:
        sub = pop[(pop['pressure_m'] > lo) & (pop['pressure_m'] <= hi)].reset_index(drop=True)
        out[name] = run(sub, reps=500)
    with open('outputs/keeper_choice.json', 'w') as f:
        json.dump(out, f, indent=2)
    for k, v in out.items():
        print(k, 'n', v['n'], 'gk passes', v['n_keeper_passes'])
        for y in ['loss_5s', 'escape_10s']:
            r = v[y]
            print(f"   {y}: keeper {r['treated_rate']:.3f} vs counterfactual {r['counterfactual_rate']:.3f}  ATT {r['att']:+.3f} "
                  f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] p~{r['p_two_sided']:.3f} (raw {r['raw_difference']:+.3f})")
        print('   propensity', v['propensity'])


if __name__ == '__main__':
    main()
