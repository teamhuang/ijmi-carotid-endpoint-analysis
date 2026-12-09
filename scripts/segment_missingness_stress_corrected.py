from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score

PKG = Path('投稿/IJMI_revision_v4/IJMI_Reproduction_Package')
sys.path.insert(0, str(PKG/'scripts'))
from data_loader import build_A, build_B, PRED, XLS
A, B = build_A(), build_B()
model = sm.Logit(A['outcome_CAD'].astype(float), sm.add_constant(A[PRED].astype(float))).fit(disp=0)
al = pd.read_excel(XLS, sheet_name='1. Allocation')
imt = pd.read_excel(XLS, sheet_name='2. IMT', na_values=['.'])
seg = [c for c in imt.columns if str(c).startswith('0M_') and str(c).endswith('_max_IMT')]
m = al[['ID']].merge(imt[['ID']+seg], on='ID', how='left')
mat = m[seg].apply(pd.to_numeric, errors='coerce').to_numpy()
complete = np.isfinite(mat).all(axis=1)
eligible = B[PRED].notna().all(axis=1).to_numpy() & complete & B['IMT_seg'].notna().to_numpy()
idx = np.flatnonzero(eligible)
lp = model.params['const'] + B.loc[idx, PRED].to_numpy() @ model.params[PRED].to_numpy()
y = (np.nanmax(mat[idx], axis=1) >= 1.1).astype(int)

def offset(lp_, y_):
    return float(brentq(lambda a: expit(lp_+a).sum()-y_.sum(), -40, 40))

def metrics(lp_, y_):
    p=expit(lp_); bs=float(np.mean((p-y_)**2)); pi=float(np.mean(y_)); null=pi*(1-pi)
    return {'brier':bs, 'auc':float(roc_auc_score(y_,p)), 'offset':offset(lp_,y_), 'prevalence':pi, 'changed_labels':int(np.sum(y_!=y))}

probs=np.array([308,62,38,17,28],dtype=float)/453
rng=np.random.default_rng(20261211); rows=[]; base=metrics(lp,y)
for condition in ['remove_1','remove_2','remove_3','remove_max','empirical_missing_segment_count']:
    vals=[]
    for _ in range(1000):
        altered=[]
        for row in mat[idx]:
            if condition=='remove_1': k=1
            elif condition=='remove_2': k=2
            elif condition=='remove_3': k=3
            elif condition=='remove_max': k=1
            else: k=int(rng.choice([0,1,2,3,4],p=probs))
            keep=np.ones(6,dtype=bool)
            if condition=='remove_max':
                maxv=np.nanmax(row); candidates=np.flatnonzero(row==maxv); keep[int(rng.choice(candidates))]=False
            else: keep[rng.choice(6,min(k,5),replace=False)]=False
            altered.append(np.nanmax(np.where(keep,row,np.nan)))
        ya=(np.asarray(altered)>=1.1).astype(int); mm=metrics(lp,ya)
        vals.append({'delta_brier':mm['brier']-base['brier'], 'delta_auc':mm['auc']-base['auc'], 'delta_offset':mm['offset']-base['offset'], 'prevalence':mm['prevalence'], 'changed_labels':mm['changed_labels']})
    df=pd.DataFrame(vals); row={'condition':condition,'n':int(len(y)),'reps':1000}
    for col in df.columns:
        row[col+'_median']=float(df[col].median()); row[col+'_ci']=[float(df[col].quantile(.025)),float(df[col].quantile(.975))]
    rows.append(row)
out={'reference_distribution_counts':[308,62,38,17,28],'reference_distribution_denominator':453,'reference_probabilities':probs.tolist(),'analytic_n':int(len(y)),'seed':20261211,'repetitions':1000,'removal_rule':'For each sampled count, positions were sampled uniformly without replacement from the six bilateral CCA, bulb and ICA fields; patients with all six segments missing were excluded rather than coded negative.','results':rows}
outdir=PKG/'results'
(outdir/'segment_missingness_stress_summary_corrected.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
pd.DataFrame(rows).to_csv(outdir/'segment_missingness_stress_summary_corrected.csv',index=False)
print(json.dumps(out,indent=2))
