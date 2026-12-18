"""Do players read lanes the way the model does? Among passes whose keeper lane has more than 2 m of
static clearance, compare how often the keeper is chosen when the moving-opponent model calls the lane
open vs blocked, standardised leave-one-match-out over (a) keeper distance + pressure and (b) every
pre-decision feature. 95% intervals refit everything in each of 1,000 match bootstrap draws.
Adapted from an independent check written during review.
Usage: python src/lane_choice.py outputs/scenes.csv 1000
All copies of each held-out match stay together. Scaling uses training moments.
Unpenalized intercept, C=1 logistic regression, main effects only.
"""
import json
import sys
import numpy as np
import pandas as pd
from scipy.special import expit
from concurrent.futures import ProcessPoolExecutor
def read(path,inrange):
    d=pd.read_csv(path)
    p=d[(d.end_type=='pass')&(d.gk_static_clearance_m>2)].copy()
    if inrange:p=p[p.gk_lane_margin_s.notna()].copy()
    p['closing_missing']=p.closing_mps.isna().astype(int)
    p['closing_mps']=p.closing_mps.fillna(0)
    p['start_regain']=p.start_type.isin('recovery pass_interception throw_in_interception free_kick_interception corner_interception goal_kick_interception'.split())
    p['start_restart']=p.start_type.isin('throw_in_reception goal_kick_reception free_kick_reception'.split())
    cols='gk_lane_open gk_distance_m pressure_m closing_mps closing_missing opp_within_5m opp_within_10m carrier_x carrier_abs_y start_regain start_restart score_diff nearest_support_m open_outfield_lanes open_forward_lanes gk_x gk_nearest_opp_m'.split()
    return np.ascontiguousarray(p[cols],dtype=float),p.pass_to_gk.to_numpy(float),np.unique(p.match_id,return_inverse=True)[1]
def run(data,freq,k):
    X,y,g=data
    X=X[:,:k]
    raw=np.column_stack([np.ones(len(X)),X])
    pred=np.zeros(2)
    weights=freq[g]
    for m in np.flatnonzero(freq):
        test=g==m
        train=(~test)&(weights>0)
        Z=raw[train];w=weights[train];a=y[train]
        # L2 on standardized coefficients equals variance-scaled penalty in original units.
        mu=w@Z/w.sum()
        pen=w@((Z-mu)**2)/w.sum()
        pen[pen<1e-14]=1;pen[0]=0
        b=np.zeros(k+1);b[0]=-2
        for _ in range(40):
            r=expit(Z@b)
            H=Z.T@((w*r*(1-r))[:,None]*Z)+np.diag(pen)
            step=np.linalg.solve(H,Z.T@(w*(a-r))-pen*b)
            b+=step
            if abs(step).max()<1e-8:break
        else:raise ArithmeticError('failed to converge')
        eta=raw[test,2:]@b[2:]+b[0]
        pred+=freq[m]*np.array([expit(eta+b[1]).sum(),expit(eta).sum()])
    return 100*np.r_[pred,pred[0]-pred[1]]/weights.sum()
def init(path):
    global data
    data=read(path,True)
def both(f):
    return np.stack([run(data,f,k) for k in [3,data[0].shape[1]]])
if __name__=='__main__':
    path=sys.argv[1]; reps=int(sys.argv[2])
    out={}
    for inrange in [False,True]:
        init(path) if inrange else None
        data=read(path,inrange)
        n=data[2].max()+1
        pt=both(np.ones(n))
        y=data[1];o=data[0][:,0]==1
        out['in_range' if inrange else 'all']=dict(n=int(len(y)),open_chosen=[int(y[o].sum()),int(o.sum())],blocked_chosen=[int(y[~o].sum()),int((~o).sum())],
            distance_pressure=pt[0].round(2).tolist(),all_features=pt[1].round(2).tolist())
        print(len(data[1]),pt,flush=True)
    if reps:
        draws=np.random.default_rng(11).multinomial(n,np.full(n,1/n),reps)
        with ProcessPoolExecutor(2,initializer=init,initargs=(path,)) as pool:
            v=np.array(list(pool.map(both,draws,chunksize=4)))
        print('refits',len(v),'95% intervals: rows=distance+pressure, full; columns=open, blocked, gap pp')
        ci=np.percentile(v,[2.5,97.5],axis=0)
        print(ci)
        out['in_range']['ci95_rows_distance_pressure_full_cols_open_blocked_gap']=ci.round(2).tolist()
    json.dump(out,open('outputs/lane_choice.json','w'),indent=2)
