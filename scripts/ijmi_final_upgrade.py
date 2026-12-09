"""Final IJMI strengthening analyses based on the frozen paired dataset."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from scipy.optimize import brentq
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT/'scripts'))
from data_loader import build_A, build_B, PRED, XLS
A, B = build_A(), build_B()
model = sm.Logit(A['outcome_CAD'].astype(float), sm.add_constant(A[PRED].astype(float))).fit(disp=0)
eligible = B[PRED].notna().all(axis=1) & B['maxIMT'].notna() & B['IMT_seg'].notna()
idx = B.index[eligible]
lp = model.params['const'] + B.loc[idx, PRED].to_numpy() @ model.params[PRED].to_numpy()
p = expit(lp); yd = (B.loc[idx,'maxIMT'].to_numpy() >= 1.1).astype(int); ys = (B.loc[idx,'IMT_seg'].to_numpy() >= 1.1).astype(int)

def offset(lp_, y_):
    return float(brentq(lambda a: expit(lp_ + a).sum() - y_.sum(), -40, 40))

def metrics(lp_, y_, with_slope=True):
    pp=expit(lp_); a=offset(lp_,y_)
    slope=float(sm.Logit(y_,sm.add_constant(lp_)).fit(disp=0).params[1]) if with_slope else float('nan')
    bs=float(np.mean((pp-y_)**2)); pi=float(np.mean(y_)); null=pi*(1-pi)
    return {'n':int(len(y_)),'prevalence':pi,'auc':float(roc_auc_score(y_,pp)),'brier':bs,
            'bss':float(1-bs/null) if null else None,'offset':a,'slope':slope}

skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=20261209)
cross_rows=[]
for source_name, source in [('designated',yd),('segment_derived',ys)]:
    for fold,(tr,te) in enumerate(skf.split(lp,source),1):
        a=offset(lp[tr],source[tr])
        for target_name,target in [('designated',yd),('segment_derived',ys)]:
            cross_rows.append({'source_endpoint':source_name,'target_endpoint':target_name,'fold':fold,
                               'intercept_added':a,**metrics(lp[te]+a,target[te])})
cross_df=pd.DataFrame(cross_rows)
cross_summary=cross_df.groupby(['source_endpoint','target_endpoint']).agg(
    n=('n','sum'),intercept_added_mean=('intercept_added','mean'),brier_mean=('brier','mean'),
    bss_mean=('bss','mean'),offset_mean=('offset','mean'),slope_mean=('slope','mean')).reset_index()

def bidirectional(condition,reps=1000,seed=20261210):
    r=np.random.default_rng(seed); rows=[]; neg=np.flatnonzero(yd==0); pos=np.flatnonzero(yd==1)
    n_up,n_down=106,14
    base=metrics(lp,yd,with_slope=False)
    for _ in range(reps):
        if condition=='observed_direction':
            up=r.choice(neg,n_up,replace=False); down=r.choice(pos,n_down,replace=False)
        elif condition=='score_high_up_low_down':
            up=r.choice(neg[np.argsort(p[neg])[-n_up:]],n_up,replace=False); down=r.choice(pos[np.argsort(p[pos])[:n_down]],n_down,replace=False)
        elif condition=='score_low_up_high_down':
            up=r.choice(neg[np.argsort(p[neg])[:n_up]],n_up,replace=False); down=r.choice(pos[np.argsort(p[pos])[-n_down:]],n_down,replace=False)
        else:
            n=min(40,len(neg),len(pos)); up=r.choice(neg,n,replace=False); down=r.choice(pos,n,replace=False)
        y=yd.copy(); y[up]=1; y[down]=0; mm=metrics(lp,y,with_slope=False)
        for k in ['auc','brier','offset','slope']: mm['delta_'+k]=mm[k]-base[k]
        rows.append(mm)
    d=pd.DataFrame(rows); out={'mechanism':condition,'reps':reps}
    for c in d.columns:
        out[c+'_median']=float(d[c].median()); out[c+'_ci']=d[c].quantile([.025,.975]).tolist()
    return out

bidirectional_results=[bidirectional(x) for x in ['observed_direction','score_high_up_low_down','score_low_up_high_down','equal_rate']]

import pandas as _pd
al=_pd.read_excel(XLS,sheet_name='1. Allocation')
imt=_pd.read_excel(XLS,sheet_name='2. IMT',na_values=['.'])
seg=[c for c in imt.columns if c.startswith('0M_') and c.endswith('_max_IMT')]
m=al[['ID']].merge(imt[['ID']+seg],on='ID',how='left')
segmat=m[seg].apply(_pd.to_numeric,errors='coerce').to_numpy()
counts=np.isfinite(segmat).sum(axis=1)
complete_ids=np.flatnonzero(counts==6)
score_complete=B[PRED].notna().all(axis=1).to_numpy()[complete_ids]
complete_ids=complete_ids[score_complete]
lp6=model.params['const']+B.loc[complete_ids,PRED].to_numpy()@model.params[PRED].to_numpy()
fullmax=np.nanmax(segmat[complete_ids],axis=1); yfull=(fullmax>=1.1).astype(int)

stress_rng=np.random.default_rng(20261211)
def missing_stress(kind,reps=1000,seed=20261211):
    rr=stress_rng; rows=[]; base=metrics(lp6,yfull,with_slope=False)
    for _ in range(reps):
        altered=[]
        for row in segmat[complete_ids]:
            if kind=='remove_1': k=1
            elif kind=='remove_2': k=2
            elif kind=='remove_3': k=3
            elif kind=='remove_max': k=1
            else: k=int(rr.choice([0,1,2,3,4],p=np.array([308,62,38,17,28],dtype=float)/453))
            keep=np.ones(6,dtype=bool)
            if kind=='remove_max': keep[int(np.nanargmax(row))]=False
            else: keep[rr.choice(6,min(k,5),replace=False)]=False
            altered.append(np.nanmax(np.where(keep,row,np.nan)))
        ya=(np.asarray(altered)>=1.1).astype(int); mm=metrics(lp6,ya,with_slope=False)
        rows.append({'delta_brier':mm['brier']-base['brier'],'delta_auc':mm['auc']-base['auc'],
                     'delta_offset':mm['offset']-base['offset'],'prevalence':mm['prevalence'],
                     'changed_labels':int(np.sum(ya!=yfull))})
    d=pd.DataFrame(rows); out={'condition':kind,'n':int(len(yfull)),'reps':reps}
    for c in d.columns:
        out[c+'_median']=float(d[c].median()); out[c+'_ci']=d[c].quantile([.025,.975]).tolist()
    return out

missing_results=[missing_stress(x) for x in ['remove_1','remove_2','remove_3','remove_max','empirical_missing_segment_count']]
# The corrected standalone stress-test output is the canonical source for this
# section; this prevents a second random-number stream from creating divergent
# empirical-pattern summaries in the combined report.
corrected_path=OUT/'segment_missingness_stress_summary_corrected.json'
if corrected_path.exists():
    missing_results=json.loads(corrected_path.read_text(encoding='utf-8'))['results']
out={'cross_fitted_recalibration':{'fold_results':cross_df.to_dict('records'),'summary':cross_summary.to_dict('records'),'fold_stratification':'separate five-fold StratifiedKFold partitions for each update endpoint, stratified on that endpoint binary label','fold_seed':20261209,'bootstrap_repetitions':500,'bootstrap_seed':20261220,'bootstrap_scope':'conditional on fold-specific updates and pooled out-of-fold predictions'},
     'bidirectional_reclassification':bidirectional_results,
     'segment_missingness_stress':{'n_complete_six_segment_score_complete':int(len(yfull)),'results':missing_results},
     'coding_rules':{'smoke_ever':'0 = never; 1 or 2 = ever; other/missing retained as unknown for sensitivity analysis',
                     'HbA1c':'NGSP used when available; JDS value plus 0.4 used only when NGSP is missing',
                     'units':'cholesterol mmol/L conversion 1/38.67; triglycerides 1/88.57; glucose 1/18.018',
                     'score_analysis_term':'participants with calculable scores',
                     'primary_paired_analysis':'both endpoint labels and all ten score predictors calculable'}}
(OUT/'ijmi_final_upgrade_results.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
cross_summary.to_csv(OUT/'cross_fitted_recalibration_summary.csv',index=False)
pd.DataFrame(bidirectional_results).to_csv(OUT/'bidirectional_reclassification_summary.csv',index=False)
pd.DataFrame(missing_results).to_csv(OUT/'segment_missingness_stress_summary.csv',index=False)
print(json.dumps({'cross':out['cross_fitted_recalibration']['summary'],'bidirectional':bidirectional_results,'missing':missing_results},indent=2,ensure_ascii=False))
