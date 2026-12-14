"""Does knowing the goalkeeper's connection structure help explain what happens next?

Three nested logistic models, evaluated with leave-one-match-out cross-validation:
  M1 pressure baseline   - how close / how fast / how many opponents, where on the pitch, how the possession started
  M2 + outfield options  - nearest support and open passing lanes to outfield teammates
  M3 + keeper structure  - keeper distance & depth, keeper lane open under the moving-opponent model,
                           lane margin, keeper time on the ball, keeper onward exits, nearest opponent to keeper
The question is M3 vs M2: does the keeper add information beyond ordinary passing options?
Uncertainty: bootstrap over matches (the matches, not the scenes, are the independent units).

Usage: python src/compare_models.py --scenes outputs/scenes.csv --out outputs/model_comparison.json
"""
import argparse
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RESTART = {'throw_in_reception', 'goal_kick_reception', 'free_kick_reception'}
REGAIN = {'recovery', 'pass_interception', 'throw_in_interception', 'free_kick_interception',
          'corner_interception', 'goal_kick_interception'}

BASE = ['pressure_m', 'closing_mps', 'closing_missing', 'opp_within_5m', 'opp_within_10m',
        'carrier_x', 'carrier_abs_y', 'start_regain', 'start_restart', 'score_diff']
OUTFIELD = ['nearest_support_m', 'open_outfield_lanes', 'open_forward_lanes']
KEEPER = ['gk_distance_m', 'gk_x', 'gk_lane_open', 'gk_lane_margin_s', 'gk_time_on_ball_s',
          'gk_onward_exits', 'gk_nearest_opp_m']
MODELS = {'M1_pressure': BASE, 'M2_plus_outfield': BASE + OUTFIELD,
          'M3_plus_keeper': BASE + OUTFIELD + KEEPER}
OUTCOMES = {'escape_10s': 'escaped the defensive third within 10 s',
            'loss_5s': 'lost the ball within 5 s'}


def prepare(df):
    d = df.copy()
    d['closing_missing'] = d['closing_mps'].isna().astype(int)
    d['closing_mps'] = d['closing_mps'].fillna(0.0)
    d['start_regain'] = d['start_type'].isin(REGAIN).astype(int)
    d['start_restart'] = d['start_type'].isin(RESTART).astype(int)
    # keep model-based seconds in a sane range; extreme values come from far-away players
    d['gk_lane_margin_s'] = d['gk_lane_margin_s'].fillna(-2.0).clip(-2, 2)
    d['gk_time_on_ball_s'] = d['gk_time_on_ball_s'].fillna(-2.0).clip(-2, 3)
    return d


def lomo_predictions(d, cols, y):
    pred = pd.Series(np.nan, index=d.index)
    for m in d['match_id'].unique():
        tr, te = d['match_id'] != m, d['match_id'] == m
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        model.fit(d.loc[tr, cols], d.loc[tr, y])
        pred[te] = model.predict_proba(d.loc[te, cols])[:, 1]
    return pred


def metrics(y, p):
    return dict(log_loss=log_loss(y, p, labels=[0, 1]), brier=brier_score_loss(y, p),
                auc=roc_auc_score(y, p) if len(set(y)) > 1 else np.nan)


def bootstrap_diff(d, y, pa, pb, reps=2000, seed=7):
    """Match-level bootstrap of (B - A) for each metric. Negative log-loss/brier diff = B better."""
    rng = np.random.default_rng(seed)
    groups = {m: np.where(d['match_id'].values == m)[0] for m in d['match_id'].unique()}
    ids = list(groups)
    yv, av, bv = d[y].values, pa.values, pb.values
    out = {k: [] for k in ('log_loss', 'brier', 'auc')}
    for _ in range(reps):
        idx = np.concatenate([groups[m] for m in rng.choice(ids, size=len(ids), replace=True)])
        ma, mb = metrics(yv[idx], av[idx]), metrics(yv[idx], bv[idx])
        for k in out:
            out[k].append(mb[k] - ma[k])
    point_a, point_b = metrics(yv, av), metrics(yv, bv)
    return {k: dict(diff=point_b[k] - point_a[k], ci95=[float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))])
            for k, v in out.items()}


def per_match_wins(d, y, pa, pb):
    wins = 0
    for m in d['match_id'].unique():
        s = d['match_id'] == m
        if log_loss(d.loc[s, y], pb[s], labels=[0, 1]) < log_loss(d.loc[s, y], pa[s], labels=[0, 1]):
            wins += 1
    return wins


def keeper_coefficients(d, y):
    """Full-sample logistic fit of M3 with standardized inputs and match-clustered SEs (for direction only)."""
    cols = MODELS['M3_plus_keeper']
    X = (d[cols] - d[cols].mean()) / d[cols].std(ddof=0)
    X = sm.add_constant(X)
    fit = sm.Logit(d[y], X).fit(disp=0, cov_type='cluster', cov_kwds={'groups': d['match_id']})
    ci = fit.conf_int()
    return {c: dict(coef_per_sd=float(fit.params[c]), ci95=[float(ci.loc[c, 0]), float(ci.loc[c, 1])],
                    p=float(fit.pvalues[c])) for c in KEEPER + OUTFIELD + ['pressure_m', 'opp_within_5m']}


def run(d, label):
    res = {'n_scenes': int(len(d)), 'n_matches': int(d['match_id'].nunique()), 'outcomes': {}}
    for y, desc in OUTCOMES.items():
        preds = {name: lomo_predictions(d, cols, y) for name, cols in MODELS.items()}
        r = {'description': desc, 'base_rate': float(d[y].mean()),
             'held_out': {name: metrics(d[y].values, p.values) for name, p in preds.items()},
             'M3_vs_M2': bootstrap_diff(d, y, preds['M2_plus_outfield'], preds['M3_plus_keeper']),
             'M2_vs_M1': bootstrap_diff(d, y, preds['M1_pressure'], preds['M2_plus_outfield']),
             'M3_better_logloss_matches': per_match_wins(d, y, preds['M2_plus_outfield'], preds['M3_plus_keeper']),
             'coefficients_M3': keeper_coefficients(d, y)}
        res['outcomes'][y] = r
        d[f'pred_{y}_M2'] = preds['M2_plus_outfield']
        d[f'pred_{y}_M3'] = preds['M3_plus_keeper']
        print(label, y, {k: round(v['log_loss'], 4) for k, v in r['held_out'].items()},
              'M3-M2 logloss', round(r['M3_vs_M2']['log_loss']['diff'], 4), np.round(r['M3_vs_M2']['log_loss']['ci95'], 4),
              'AUC', {k: round(v['auc'], 3) for k, v in r['held_out'].items()}, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', default='outputs/scenes.csv')
    ap.add_argument('--out', default='outputs/model_comparison.json')
    a = ap.parse_args()
    d = prepare(pd.read_csv(a.scenes))
    result = {'all_scenes': run(d, 'all'),
              'pressured_5m': run(d[d['pressure_m'] <= 5].copy(), 'pressure<=5m'),
              'features': {k: v for k, v in MODELS.items()}}
    with open(a.out, 'w') as f:
        json.dump(result, f, indent=2, default=float)
    d.to_csv(a.out.replace('.json', '_predictions.csv'), index=False)


if __name__ == '__main__':
    main()
