from pathlib import Path
import json, sys, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from scipy.optimize import brentq
from scipy.stats import spearmanr, pearsonr, binomtest
from sklearn.metrics import roc_auc_score

PKG = Path('投稿/IJMI_revision_v4/IJMI_Reproduction_Package')
sys.path.insert(0, str(PKG / 'scripts'))
from data_loader import build_A, build_B, PRED, XLS

A, B = build_A(), build_B()
model = sm.Logit(A['outcome_CAD'].astype(float), sm.add_constant(A[PRED].astype(float))).fit(disp=0)
al = pd.read_excel(XLS, sheet_name='1. Allocation')
imt = pd.read_excel(XLS, sheet_name='2. IMT', na_values=['.'])
m = al[['ID']].merge(imt, on='ID', how='left')
seg_cols = [c for c in imt.columns if str(c).startswith('0M_') and str(c).endswith('_max_IMT')]
segmat = m[seg_cols].apply(pd.to_numeric, errors='coerce').to_numpy()
left = pd.to_numeric(m['0M_Left_CCA_max_IMT'], errors='coerce')
right = pd.to_numeric(m['0M_Right_CCA_max_IMT'], errors='coerce')
cca = pd.concat([left, right], axis=1).max(axis=1, skipna=True)
complete_six = np.isfinite(segmat).all(axis=1)
eligible = B[PRED].notna().all(axis=1).to_numpy() & B['maxIMT'].notna().to_numpy() & complete_six & cca.notna().to_numpy()
idx = np.flatnonzero(eligible)
lp = model.params['const'] + B.loc[idx, PRED].to_numpy() @ model.params[PRED].to_numpy()
pred = expit(lp)
D = B.loc[idx, 'maxIMT'].to_numpy(dtype=float)
C = cca.iloc[idx].to_numpy(dtype=float)
S = np.nanmax(segmat[idx], axis=1)
Y = {'D': (D >= 1.1).astype(int), 'C': (C >= 1.1).astype(int), 'S': (S >= 1.1).astype(int)}

def offset(lp_, y_):
    return float(brentq(lambda a: expit(lp_ + a).sum() - y_.sum(), -40, 40))

def score(y, lp_=lp, p_=pred):
    bs = float(np.mean((p_-y)**2)); pi = float(np.mean(y)); null = pi*(1-pi)
    try: auc = float(roc_auc_score(y,p_))
    except Exception: auc = None
    try: off = offset(lp_,y)
    except Exception: off = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            slope = float(sm.Logit(y, sm.add_constant(lp_)).fit(disp=0).params[1])
    except Exception: slope = None
    return {'n':int(len(y)), 'positive_n':int(y.sum()), 'prevalence':float(pi), 'auc':auc, 'brier':bs, 'null_brier':float(null), 'bss':(float(1-bs/null) if null else None), 'offset':off, 'slope':slope}

def agreement(a,b):
    po=float(np.mean(a==b)); pe=float(a.mean()*b.mean()+(1-a.mean())*(1-b.mean()))
    up=int(np.sum((a==0)&(b==1))); down=int(np.sum((a==1)&(b==0)))
    pp=int(np.sum((a==1)&(b==1))); nn=int(np.sum((a==0)&(b==0)))
    return {'agreement':po,'discordance':1-po,'kappa':((po-pe)/(1-pe) if pe!=1 else None),'positive_specific_agreement':2*pp/(2*pp+up+down),'negative_specific_agreement':2*nn/(2*nn+up+down),'up':up,'down':down,'mcnemar_exact_p':float(binomtest(min(up,down),n=up+down,p=.5).pvalue) if up+down else None}

point_metrics={k:score(v) for k,v in Y.items()}
metrics=['auc','brier','bss','offset','slope']
point_differences={}
for a,b in [('D','C'),('C','S'),('D','S')]:
    point_differences[f'{a}_minus_{b}']={m:(point_metrics[a][m]-point_metrics[b][m]) for m in metrics}
for m in metrics:
    assert np.isclose(point_differences['D_minus_C'][m]+point_differences['C_minus_S'][m], point_differences['D_minus_S'][m], atol=1e-10), f'additivity failure for {m}'
pairwise={f'{a}_vs_{b}':agreement(Y[a],Y[b]) for a,b in [('D','C'),('C','S'),('D','S')]}
joint={}
for d,c,s in zip(Y['D'],Y['C'],Y['S']): joint[f'{d}{c}{s}']=joint.get(f'{d}{c}{s}',0)+1

rng=np.random.default_rng(20261213); boot=[]
for _ in range(2000):
    ii=rng.integers(0,len(idx),len(idx)); lpb=lp[ii]; pp=pred[ii]; smet={k:score(v[ii],lpb,pp) for k,v in Y.items()}
    row={'R':float(np.mean(Y['D'][ii]!=Y['S'][ii])-np.mean(Y['D'][ii]!=Y['C'][ii]))}
    for metric in ['auc','brier','bss','offset','slope']:
        for a,b in [('D','C'),('C','S'),('D','S')]:
            row[f'{a}-{b}_{metric}']=(smet[a][metric]-smet[b][metric]) if smet[a][metric] is not None and smet[b][metric] is not None else None
    boot.append(row)
bootdf=pd.DataFrame(boot)
def ci(col):
    v=bootdf[col].dropna().to_numpy(); return [float(np.quantile(v,.025)),float(np.quantile(v,.975))]

vals={'D':D,'C':C,'S':S}; continuous={}
for k,v in vals.items(): continuous[k]={'median':float(np.median(v)),'q1':float(np.quantile(v,.25)),'q3':float(np.quantile(v,.75)),'min':float(v.min()),'max':float(v.max())}
for a,b in [('D','C'),('C','S'),('D','S')]:
    x,y=vals[a],vals[b]; continuous[f'{a}_vs_{b}']={'difference_median':float(np.median(x-y)),'absolute_difference_median':float(np.median(np.abs(x-y))),'within_0_1_mm':float(np.mean(np.abs(x-y)<=.1)),'pearson_r':float(pearsonr(x,y).statistic),'spearman_rho':float(spearmanr(x,y).statistic)}
out={'analysis_name':'Anatomical scope harmonization of carotid ultrasound endpoints and its impact on prediction model evaluation','analysis_type':'post hoc exploratory','n':int(len(idx)),'threshold_mm':1.1,'cca_fields':['0M_Left_CCA_max_IMT','0M_Right_CCA_max_IMT'],'six_segment_fields':seg_cols,'point_metrics':point_metrics,'point_differences':point_differences,'pairwise_agreement':pairwise,'joint_patterns':joint,'continuous_summaries':continuous,'bootstrap_repetitions':2000,'bootstrap_seed':20261213,'bootstrap_ci':{c:ci(c) for c in bootdf.columns},'constraints':{'point_difference_additivity':True,'C_leq_S_all':bool(np.all(C<=S)),'YC_leq_YS_all':bool(np.all(Y['C']<=Y['S'])),'all_labels_resampled_together':True}}
outdir=PKG/'results'
(outdir/'cca_semantic_comparison_full.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
pd.DataFrame([{'endpoint':k,**v} for k,v in point_metrics.items()]).to_csv(outdir/'cca_semantic_metrics.csv',index=False)
pd.DataFrame([{'pair':k,**v} for k,v in pairwise.items()]).to_csv(outdir/'cca_semantic_agreement.csv',index=False)
pd.DataFrame([{'pattern':k,'n':v} for k,v in joint.items()]).to_csv(outdir/'cca_joint_patterns.csv',index=False)
print(json.dumps(out,indent=2))
