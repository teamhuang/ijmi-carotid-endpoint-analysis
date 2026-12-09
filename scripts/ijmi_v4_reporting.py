from pathlib import Path
import json, sys
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from scipy.optimize import brentq
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

ROOT=Path('投稿/IJMI_revision_v3/IJMI_Reproduction_Package')
OUT=Path('revision_v17/reproduction_audit/ijmi_v4_reporting'); OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'scripts'))
from data_loader import build_A, build_B, PRED
A,B=build_A(),build_B(); model=sm.Logit(A['outcome_CAD'].astype(float),sm.add_constant(A[PRED].astype(float))).fit(disp=0)
eligible=B[PRED].notna().all(axis=1)&B['maxIMT'].notna()&B['IMT_seg'].notna(); ix=B.index[eligible]
lp=model.params['const']+B.loc[ix,PRED].to_numpy()@model.params[PRED].to_numpy(); yd=(B.loc[ix,'maxIMT'].to_numpy()>=1.1).astype(int); ys=(B.loc[ix,'IMT_seg'].to_numpy()>=1.1).astype(int)

def offset(lp_,y_):
    return float(brentq(lambda a: expit(lp_+a).sum()-y_.sum(),-40,40))
def basic(lp_,y_):
    p=expit(lp_); bs=float(np.mean((p-y_)**2)); pi=float(np.mean(y_)); null=pi*(1-pi)
    return {'brier':bs,'bss':1-bs/null if null else None,'offset':offset(lp_,y_),'auc':float(roc_auc_score(y_,p))}
def bootstrap(lp_,y_,n=500,seed=20261220):
    r=np.random.default_rng(seed); vals=[]
    for _ in range(n):
        j=r.integers(0,len(y_),len(y_)); vals.append(basic(lp_[j],y_[j]))
    d=pd.DataFrame(vals); return {k:[float(d[k].quantile(.025)),float(d[k].quantile(.975))] for k in d.columns}

skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=20261209)
rows=[]; oof={}
for source_name,source in [('original',None),('designated',yd),('segment_derived',ys)]:
    for target_name,target in [('designated',yd),('segment_derived',ys)]:
        pred=np.full(len(lp),np.nan)
        if source_name=='original':
            pred[:]=lp
        else:
            for tr,te in skf.split(lp,source):
                a=offset(lp[tr],source[tr]); pred[te]=lp[te]+a
        m=basic(pred,target); ci=bootstrap(pred,target)
        rows.append({'update_model':source_name,'evaluation_endpoint':target_name,**m,
                     'brier_95ci':ci['brier'],'bss_95ci':ci['bss'],'offset_95ci':ci['offset'],'auc_95ci':ci['auc']})
        oof[source_name+'__'+target_name]=pred.tolist()
df=pd.DataFrame(rows); df.to_csv(OUT/'s17_crossfit_with_original.csv',index=False)
# S19 uses the already generated, deterministic 1,000-repetition mechanisms.
old=json.loads((ROOT/'results'/'ijmi_final_upgrade_results.json').read_text(encoding='utf-8'))
base_bss=0.03699367257783415
s19=[]
for x in old['bidirectional_reclassification']:
    name=x['mechanism']; up,down=(106,14) if name!='equal_rate' else (40,40)
    if name=='observed_direction': label='Observed-count-matched relabelling (106 up, 14 down)'
    elif name=='score_high_up_low_down': label='Score-high up / score-low down'
    elif name=='score_low_up_high_down': label='Score-low up / score-high down'
    else: label='Equal-rate reclassification'
    s19.append({'scenario':label,'negative_to_positive':up,'positive_to_negative':down,'net_change':up-down,
                'delta_auc':x['delta_auc_median'],'delta_auc_95ci':x['delta_auc_ci'],
                'delta_brier':x['delta_brier_median'],'delta_brier_95ci':x['delta_brier_ci'],
                'delta_bss':x['bss_median']-base_bss,
                'delta_offset':x['delta_offset_median'],'delta_offset_95ci':x['delta_offset_ci'],'repetitions':x['reps']})
pd.DataFrame(s19).to_csv(OUT/'s19_bidirectional.csv',index=False)
(Path(OUT/'v4_reporting_results.json')).write_text(json.dumps({'s17':rows,'s19':s19},indent=2,ensure_ascii=False),encoding='utf-8')
print(df.to_string(index=False)); print(pd.DataFrame(s19).to_string(index=False))
